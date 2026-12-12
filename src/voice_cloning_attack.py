"""
Zero-shot voice-conversion attack (FreeVC24, coqui-tts) against zero-shot cosine on
ReDimNet: evasion and impersonation. Set KV_SAVE_AUDIO=<dir> to keep the converted
audio (never redistribute it: see the data use agreement).

Usage:
    python src/voice_cloning_attack.py [--n-pairs] [--seed] [--match-demographics] [--neg-ratio]
"""
import argparse
import json
import math
import os
import tempfile

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

from evaluate import compute_eer_weighted, dedupe_positive_scores, eer_threshold
from extract_embeddings import RedimnetFrontend, TARGET_SR
from pairs_dataset import PairSet, build_label_encoders, load_rows
from voice_disguise_attack import encode_wav, load_mono

_SAVE_DIR = os.environ.get("KV_SAVE_AUDIO")


def _save_audio(wav, kind, attack, pi):
    if not _SAVE_DIR:
        return
    d = os.path.join(_SAVE_DIR, kind, attack)
    os.makedirs(d, exist_ok=True)
    sf.write(os.path.join(d, f"{int(pi):05d}.wav"), np.asarray(wav, dtype=np.float32).reshape(-1), TARGET_SR)


# Clips run up to 297s (p95=47s, p99=144s, mean~21s) in this dataset.
# FreeVC's WavLM content encoder uses relative-position attention bias that
# scales quadratically with clip length, and OOMs on GPU on the long tail
# (observed: an ~2min+ clip tried to allocate 11GB for one attention layer).
# Trimming to this cap covers the large majority of clips unmodified.
MAX_VC_SECONDS = 30.0


def norm_path(rel_path):
    # CSV paths were recorded on a Windows machine and use backslash
    # separators; os.path.join silently fails to resolve these on Linux
    # (see diarization_audit.py's identical fix).
    return os.path.join(ROOT, rel_path.replace("\\", "/"))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
VC_MODEL_NAME = "voice_conversion_models/multilingual/vctk/freevc24"


def wilson_ci(successes, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    phat = successes / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    margin = (z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n))) / denom
    return phat, max(0.0, center - margin), min(1.0, center + margin)


def trimmed_copy(path, max_seconds=MAX_VC_SECONDS):
    """Returns (path_to_use, is_temp). Trims to max_seconds via a temp file
    only when the clip actually exceeds it, to avoid the OOM described above."""
    info = sf.info(path)
    if info.duration <= max_seconds:
        return path, False
    data, sr = sf.read(path, dtype="float32", frames=int(max_seconds * info.samplerate))
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    sf.write(tmp.name, data, sr)
    return tmp.name, True


def convert_and_resample(vc, source_path, target_path):
    """Voice-convert source_path's content into target_path's timbre, then
    resample FreeVC24's 24kHz output down to the TARGET_SR the rest of this
    codebase's front ends expect."""
    src, src_is_temp = trimmed_copy(source_path)
    tgt, tgt_is_temp = trimmed_copy(target_path)
    try:
        converted = vc.voice_conversion(source_wav=src, target_wav=tgt)
    finally:
        if src_is_temp:
            os.remove(src)
        if tgt_is_temp:
            os.remove(tgt)
    wav = torch.from_numpy(np.asarray(converted, dtype=np.float32)).unsqueeze(0)
    wav = torchaudio.functional.resample(wav, vc.voice_converter.output_sample_rate, TARGET_SR)
    return wav.squeeze(0).numpy()


_PER_TRIAL = {"evasion": [], "impersonation": []}  # round-2 patch 2026-11-28


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-pairs", type=int, default=50, help="pairs sampled per attack condition")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--match-demographics", action="store_true",
                         help="Score/threshold under the primary matched protocol instead of legacy "
                              "(pairs_dataset.py's identical flag); tau* and baseline EER are then "
                              "computed under unique-positive-weighted EER, matching every headline table.")
    parser.add_argument("--neg-ratio", type=int, default=1)
    args = parser.parse_args()
    tag = "_matched" if args.match_demographics else ""
    if args.n_pairs != 50:
        tag += f"_n{args.n_pairs}"

    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = load_rows()
    embeddings = {k: v.float() for k, v in torch.load(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "embeddings_redimnet.pt")).items()}
    gender_enc, lang_enc = build_label_encoders(rows)

    test_set = PairSet(rows, embeddings, gender_enc, lang_enc, "test", seed=0)
    test_pc = test_set.parent_child_pairs(neg_ratio=args.neg_ratio, match_demographics=args.match_demographics)

    parent_emb_all = torch.stack([p["parent_emb"] for p in test_pc])
    child_emb_all = torch.stack([p["child_emb"] for p in test_pc])
    neg_child_emb_all = torch.stack([p["neg_child_emb"] for p in test_pc])
    pos_score_all = F.cosine_similarity(parent_emb_all, child_emb_all, dim=-1).numpy()
    neg_score_all = F.cosine_similarity(parent_emb_all, neg_child_emb_all, dim=-1).numpy()
    all_scores = np.concatenate([pos_score_all, neg_score_all])
    all_labels = np.concatenate([np.ones(len(test_pc)), np.zeros(len(test_pc))])
    positive_ids = [p["positive_id"] for p in test_pc] * 2
    # Under match_demographics's up-to-neg_ratio-per-positive sampling, a
    # positive appears once per sampled negative -- dedupe before deriving
    # tau*/baseline EER so both match the unique-positive-weighted
    # convention every headline table uses, not the naive/duplicated one.
    dedup_pos, dedup_neg = dedupe_positive_scores(all_scores, all_labels, positive_ids)
    dedup_scores = np.concatenate([dedup_pos, dedup_neg])
    dedup_labels = np.concatenate([np.ones(len(dedup_pos)), np.zeros(len(dedup_neg))])
    tau = eer_threshold(dedup_scores, dedup_labels)
    baseline_eer = compute_eer_weighted(dedup_pos, dedup_neg)
    print(f"Baseline zero-shot cosine (ReDimNet, test{tag}): EER={baseline_eer:.4f}, "
          f"decision threshold tau*={tau:.4f} (n_pos={len(dedup_pos)}, n_neg={len(dedup_neg)})")

    path_by_emb_id = {id(v): k for k, v in embeddings.items()}
    rng = np.random.RandomState(args.seed)

    print(f"Loading FreeVC24 ({VC_MODEL_NAME}) for zero-shot voice conversion...")
    from TTS.api import TTS
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vc = TTS(model_name=VC_MODEL_NAME, progress_bar=False).to(device)

    print("Loading ReDimNet front end for on-the-fly encoding of converted audio...")
    frontend = RedimnetFrontend()

    # --- Attack 1: evasion (convert the child into an unrelated donor's voice) ---
    # Sample from unique positives only (see voice_disguise_attack.py's
    # identical fix): under match_demographics a positive can appear up to
    # neg_ratio times, and converting the same physical clip repeatedly
    # would be redundant, not a larger sample. No-op at neg_ratio=1.
    seen_pids = set()
    unique_pos_idx = []
    for i, pid in enumerate(positive_ids[:len(test_pc)]):
        if pid not in seen_pids:
            seen_pids.add(pid)
            unique_pos_idx.append(i)
    unique_pos_idx = np.array(unique_pos_idx)
    idx = unique_pos_idx[rng.choice(len(unique_pos_idx), size=min(args.n_pairs, len(unique_pos_idx)), replace=False)]
    ev_n, ev_succeeded, ev_score_drops, ev_skipped = 0, 0, [], 0
    print(f"\n--- Evasion attack (voice conversion): disguising the child in {len(idx)} genuine pairs ---")
    for i, pi in enumerate(idx):
        p = test_pc[pi]
        parent_emb = p["parent_emb"]
        child_path = path_by_emb_id.get(id(p["child_emb"]))
        donor_path = path_by_emb_id.get(id(p["neg_child_emb"]))  # a real, different-family individual
        if child_path is None or donor_path is None:
            ev_skipped += 1
            continue
        baseline_score = pos_score_all[pi]
        try:
            converted = convert_and_resample(
                vc, norm_path(child_path), norm_path(donor_path))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            ev_skipped += 1
            continue
        converted_emb = encode_wav(frontend, converted)
        _save_audio(converted, "vc", "evasion", pi)
        new_score = F.cosine_similarity(parent_emb.unsqueeze(0), converted_emb.unsqueeze(0)).item()
        ev_n += 1
        ev_succeeded += int(new_score < tau)
        ev_score_drops.append(baseline_score - new_score)
        _PER_TRIAL["evasion"].append({"trial_index": int(pi), "baseline_score": float(baseline_score), "score": float(new_score)})
        if (i + 1) % 10 == 0:
            print(f"  ...{i + 1}/{len(idx)} genuine pairs processed")

    ev_rate, ev_lo, ev_hi = wilson_ci(ev_succeeded, ev_n)
    ev_mean_drop = float(np.mean(ev_score_drops)) if ev_score_drops else float("nan")
    print(f"\nEvasion (voice conversion) results: success rate {ev_rate:.3f} "
          f"[{ev_lo:.3f}, {ev_hi:.3f}] ({ev_succeeded}/{ev_n}, {ev_skipped} skipped), "
          f"mean score drop {ev_mean_drop:+.4f}")

    # --- Attack 2: impersonation (convert the impostor into the target parent's voice) ---
    idx2 = rng.choice(len(test_pc), size=min(args.n_pairs, len(test_pc)), replace=False)
    imp_n, imp_succeeded, imp_score_rises, imp_skipped = 0, 0, [], 0
    print(f"\n--- Impersonation attack (voice conversion): cloning toward the target's voice, {len(idx2)} pairs ---")
    for i, pi in enumerate(idx2):
        p = test_pc[pi]
        parent_emb = p["parent_emb"]
        parent_path = path_by_emb_id.get(id(parent_emb))
        impostor_path = path_by_emb_id.get(id(p["neg_child_emb"]))
        if parent_path is None or impostor_path is None:
            imp_skipped += 1
            continue
        baseline_score = neg_score_all[pi]
        try:
            converted = convert_and_resample(
                vc, norm_path(impostor_path), norm_path(parent_path))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            imp_skipped += 1
            continue
        converted_emb = encode_wav(frontend, converted)
        _save_audio(converted, "vc", "impersonation", pi)
        new_score = F.cosine_similarity(parent_emb.unsqueeze(0), converted_emb.unsqueeze(0)).item()
        imp_n += 1
        imp_succeeded += int(new_score > tau)
        imp_score_rises.append(new_score - baseline_score)
        _PER_TRIAL["impersonation"].append({"trial_index": int(pi), "baseline_score": float(baseline_score), "score": float(new_score)})
        if (i + 1) % 10 == 0:
            print(f"  ...{i + 1}/{len(idx2)} non-kin pairs processed")

    imp_rate, imp_lo, imp_hi = wilson_ci(imp_succeeded, imp_n)
    imp_mean_rise = float(np.mean(imp_score_rises)) if imp_score_rises else float("nan")
    print(f"\nImpersonation (voice conversion) results: success rate {imp_rate:.3f} "
          f"[{imp_lo:.3f}, {imp_hi:.3f}] ({imp_succeeded}/{imp_n}, {imp_skipped} skipped), "
          f"mean score rise {imp_mean_rise:+.4f}")

    results = {
        "vc_model": VC_MODEL_NAME,
        "baseline_eer": baseline_eer, "tau_star": tau,
        "evasion": {
            "n": ev_n, "succeeded": ev_succeeded, "success_rate": ev_rate,
            "ci_lower": ev_lo, "ci_upper": ev_hi,
            "skipped": ev_skipped, "mean_score_drop": ev_mean_drop,
        },
        "impersonation": {
            "n": imp_n, "succeeded": imp_succeeded, "success_rate": imp_rate,
            "ci_lower": imp_lo, "ci_upper": imp_hi,
            "skipped": imp_skipped, "mean_score_rise": imp_mean_rise,
        },
    }
    results["per_trial"] = _PER_TRIAL
    results["pos_score_all"] = [float(x) for x in pos_score_all]
    results["neg_score_all"] = [float(x) for x in neg_score_all]
    out_path = os.path.join(RESULTS_DIR, f"voice_cloning_attack{tag}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
