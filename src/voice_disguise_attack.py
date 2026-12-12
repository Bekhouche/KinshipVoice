"""
Pitch-scaling attack (evasion and F0-matched impersonation) against zero-shot cosine
on ReDimNet.

Usage:
    python src/voice_disguise_attack.py [--n-pairs] [--seed] [--match-demographics] [--neg-ratio]
"""
import argparse
import json
import os
from fractions import Fraction

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly

from evaluate import compute_eer_weighted, dedupe_positive_scores, eer_threshold
from extract_embeddings import RedimnetFrontend, TARGET_SR
from pairs_dataset import PairSet, build_label_encoders, load_rows
import train as T

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

EVASION_SHIFTS = [-8, -4, -2, 2, 4, 8]  # semitones
MAX_TARGETED_SHIFT = 12  # cap the impersonation shift to keep the disguised audio non-degenerate


def load_mono(path):
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != TARGET_SR:
        raise ValueError(f"expected {TARGET_SR} Hz, got {sr} for {path}")
    return wav


def pitch_shift(wav, n_steps):
    """Fast varispeed-style pitch shift via polyphase resampling."""
    ratio = 2 ** (n_steps / 12)
    frac = Fraction(ratio).limit_denominator(1000)
    return resample_poly(wav, frac.numerator, frac.denominator).astype(np.float32)


def mean_f0(wav, sr=TARGET_SR):
    import librosa
    f0, _, _ = librosa.pyin(wav, fmin=60, fmax=400, sr=sr)
    val = np.nanmean(f0)
    return float(val) if not np.isnan(val) else None


def encode_wav(frontend, wav):
    t = torch.from_numpy(wav).unsqueeze(0)
    with torch.no_grad():
        return frontend.model(t).squeeze().detach().cpu()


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

    print("Loading ReDimNet front end for on-the-fly encoding of disguised audio...")
    frontend = RedimnetFrontend()

    # --- Attack 1: evasion (disguise the child in a genuine pair) ---
    # Sample from unique positives only (first occurrence per positive_id):
    # under match_demographics a positive can appear up to neg_ratio times
    # (once per sampled negative), and disguising the same physical clip
    # against the same parent repeatedly would be redundant, not a larger
    # sample. A no-op reduction at neg_ratio=1 (every positive already
    # appears exactly once).
    seen_pids = set()
    unique_pos_idx = []
    for i, pid in enumerate(positive_ids[:len(test_pc)]):
        if pid not in seen_pids:
            seen_pids.add(pid)
            unique_pos_idx.append(i)
    unique_pos_idx = np.array(unique_pos_idx)
    idx = unique_pos_idx[rng.choice(len(unique_pos_idx), size=min(args.n_pairs, len(unique_pos_idx)), replace=False)]
    evasion_results = {str(s): {"n": 0, "succeeded": 0, "score_drops": []} for s in EVASION_SHIFTS}
    print(f"\n--- Evasion attack: disguising the child in {len(idx)} genuine pairs ---")
    for i, pi in enumerate(idx):
        p = test_pc[pi]
        parent_emb = p["parent_emb"]
        child_path = path_by_emb_id.get(id(p["child_emb"]))
        if child_path is None:
            continue
        baseline_score = pos_score_all[pi]
        # CSV paths were recorded on a Windows machine and use backslash
        # separators, which os.path.join silently fails to resolve on Linux
        # (see diarization_audit.py's identical fix). This script's cited
        # numbers came from a run on that Windows machine, so this bug was
        # never triggered until it was actually re-run on Linux.
        wav = load_mono(os.path.join(ROOT, child_path.replace("\\", "/")))
        for s in EVASION_SHIFTS:
            disguised = pitch_shift(wav, s)
            disguised_emb = encode_wav(frontend, disguised)
            new_score = F.cosine_similarity(parent_emb.unsqueeze(0), disguised_emb.unsqueeze(0)).item()
            key = str(s)
            evasion_results[key]["n"] += 1
            evasion_results[key]["succeeded"] += int(new_score < tau)
            evasion_results[key]["score_drops"].append(baseline_score - new_score)
            _PER_TRIAL["evasion"].append({"trial_index": int(pi), "shift": s, "baseline_score": float(baseline_score), "score": float(new_score)})
        if (i + 1) % 10 == 0:
            print(f"  ...{i + 1}/{len(idx)} genuine pairs processed")

    print("\nEvasion attack results (genuine pair disguised -> does it fall below tau*?):")
    for s in EVASION_SHIFTS:
        r = evasion_results[str(s)]
        rate = r["succeeded"] / max(1, r["n"])
        mean_drop = float(np.mean(r["score_drops"])) if r["score_drops"] else float("nan")
        print(f"  {s:+d} semitones: success rate {rate:.1%} ({r['succeeded']}/{r['n']}), "
              f"mean score drop {mean_drop:+.4f}")

    # --- Attack 2: impersonation (disguise the impostor toward the target parent's F0) ---
    idx2 = rng.choice(len(test_pc), size=min(args.n_pairs, len(test_pc)), replace=False)
    imp_n, imp_succeeded, imp_score_rises, imp_skipped = 0, 0, [], 0
    print(f"\n--- Impersonation attack: disguising the impostor toward the target's F0, {len(idx2)} pairs ---")
    for i, pi in enumerate(idx2):
        p = test_pc[pi]
        parent_emb = p["parent_emb"]
        parent_path = path_by_emb_id.get(id(parent_emb))
        neg_child_path = path_by_emb_id.get(id(p["neg_child_emb"]))
        if parent_path is None or neg_child_path is None:
            imp_skipped += 1
            continue
        baseline_score = neg_score_all[pi]

        parent_wav = load_mono(os.path.join(ROOT, parent_path.replace("\\", "/")))
        impostor_wav = load_mono(os.path.join(ROOT, neg_child_path.replace("\\", "/")))
        parent_f0 = mean_f0(parent_wav)
        impostor_f0 = mean_f0(impostor_wav)
        if parent_f0 is None or impostor_f0 is None:
            imp_skipped += 1
            continue

        needed_shift = 12 * np.log2(parent_f0 / impostor_f0)
        needed_shift = float(np.clip(needed_shift, -MAX_TARGETED_SHIFT, MAX_TARGETED_SHIFT))
        disguised = pitch_shift(impostor_wav, needed_shift)
        disguised_emb = encode_wav(frontend, disguised)
        new_score = F.cosine_similarity(parent_emb.unsqueeze(0), disguised_emb.unsqueeze(0)).item()

        imp_n += 1
        imp_succeeded += int(new_score > tau)
        imp_score_rises.append(new_score - baseline_score)
        _PER_TRIAL["impersonation"].append({"trial_index": int(pi), "baseline_score": float(baseline_score), "score": float(new_score)})
        if (i + 1) % 10 == 0:
            print(f"  ...{i + 1}/{len(idx2)} non-kin pairs processed")

    imp_rate = imp_succeeded / max(1, imp_n)
    mean_rise = float(np.mean(imp_score_rises)) if imp_score_rises else float("nan")
    print(f"\nImpersonation attack results (impostor disguised toward target F0 -> does it "
          f"rise above tau*?): success rate {imp_rate:.1%} ({imp_succeeded}/{imp_n}, "
          f"{imp_skipped} skipped/unresolvable F0), mean score rise {mean_rise:+.4f}")

    results = {
        "baseline_eer": baseline_eer, "tau_star": tau,
        "evasion": {str(s): {
            "n": evasion_results[str(s)]["n"],
            "succeeded": evasion_results[str(s)]["succeeded"],
            "success_rate": evasion_results[str(s)]["succeeded"] / max(1, evasion_results[str(s)]["n"]),
            "mean_score_drop": float(np.mean(evasion_results[str(s)]["score_drops"]))
            if evasion_results[str(s)]["score_drops"] else None,
        } for s in EVASION_SHIFTS},
        "impersonation": {
            "n": imp_n, "succeeded": imp_succeeded, "success_rate": imp_rate,
            "skipped": imp_skipped, "mean_score_rise": mean_rise,
        },
    }
    results["per_trial"] = _PER_TRIAL
    results["pos_score_all"] = [float(x) for x in pos_score_all]
    results["neg_score_all"] = [float(x) for x in neg_score_all]
    out_path = os.path.join(RESULTS_DIR, f"voice_disguise_attack{tag}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
