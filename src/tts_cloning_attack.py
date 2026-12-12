"""
Zero-shot TTS cloning attack (XTTS-v2, coqui-tts) against zero-shot cosine on
ReDimNet, with a fixed sentence in English or, with --match-language, translated into
the reference speaker's language when XTTS-v2 supports it. Set KV_SAVE_AUDIO=<dir> to
keep the synthesized audio (never redistribute it: see the data use agreement).

Usage:
    python src/tts_cloning_attack.py [--n-pairs] [--seed] [--match-demographics] [--neg-ratio] [--match-language]
"""
import argparse
import json
import math
import os
import tempfile

os.environ.setdefault("COQUI_TOS_AGREED", "1")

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


# XTTS-v2 has no documented hard input-length cap the way FreeVC24's WavLM
# content encoder does (voice_cloning_attack.py's MAX_VC_SECONDS), but a
# very long reference clip still costs more to encode for no benefit --
# XTTS-v2's speaker-conditioning only needs a few seconds. Trimmed the same
# way for consistency and to bound worst-case runtime.
MAX_REF_SECONDS = 30.0

FIXED_TEXT = ("The quick brown fox jumps over the lazy dog near the riverbank "
              "while the old clock on the wall keeps perfect time.")
FIXED_LANGUAGE = "en"

# --match-language: FIXED_TEXT translated into the XTTS-v2 languages that
# occur in the test split. Speakers whose languages are all unsupported
# (bn, ne, te, ta, ur, ...) keep the English sentence.
LANG_TEXT = {
    "en": FIXED_TEXT,
    "hi": ("तेज़ भूरी लोमड़ी नदी के किनारे आलसी कुत्ते के ऊपर से कूदती है, "
           "जबकि दीवार पर लगी पुरानी घड़ी बिल्कुल सही समय बताती रहती है।"),
    "es": ("El rápido zorro marrón salta sobre el perro perezoso cerca de la orilla del río, "
           "mientras el viejo reloj de la pared marca la hora exacta."),
    "fr": ("Le renard brun rapide saute par-dessus le chien paresseux près de la rive, "
           "tandis que la vieille horloge au mur garde l'heure exacte."),
    "pt": ("A rápida raposa marrom salta sobre o cão preguiçoso perto da margem do rio, "
           "enquanto o velho relógio da parede marca a hora certa."),
    "ko": "재빠른 갈색 여우가 강가에서 게으른 개를 뛰어넘는 동안 벽에 걸린 오래된 시계는 정확한 시간을 지킨다.",
    "ja": "素早い茶色の狐が川辺で怠けた犬を飛び越える間、壁の古い時計は正確な時を刻み続ける。",
}

TTS_MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"


def norm_path(rel_path):
    return os.path.join(ROOT, rel_path.replace("\\", "/"))


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def wilson_ci(successes, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    phat = successes / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    margin = (z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n))) / denom
    return phat, max(0.0, center - margin), min(1.0, center + margin)


def trimmed_copy(path, max_seconds=MAX_REF_SECONDS):
    info = sf.info(path)
    if info.duration <= max_seconds:
        return path, False
    data, sr = sf.read(path, dtype="float32", frames=int(max_seconds * info.samplerate))
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    sf.write(tmp.name, data, sr)
    return tmp.name, True


def synthesize_and_resample(tts, reference_path, text=FIXED_TEXT, language=FIXED_LANGUAGE):
    """Synthesizes FIXED_TEXT cloned toward reference_path's speaker, then
    resamples XTTS-v2's 24kHz output down to TARGET_SR."""
    ref, ref_is_temp = trimmed_copy(reference_path)
    try:
        wav_list = tts.tts(text=text, speaker_wav=ref, language=language)
    finally:
        if ref_is_temp:
            os.remove(ref)
    wav = torch.tensor(wav_list, dtype=torch.float32).unsqueeze(0)
    wav = torchaudio.functional.resample(wav, 24000, TARGET_SR)
    return wav.squeeze(0).numpy()


_PER_TRIAL = {"evasion": [], "impersonation": []}  # round-2 patch 2026-11-28


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-pairs", type=int, default=50, help="pairs sampled per attack condition")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--match-demographics", action="store_true")
    parser.add_argument("--neg-ratio", type=int, default=1)
    parser.add_argument("--match-language", action="store_true",
                        help="synthesize in the reference speaker's language when XTTS-v2 supports it")
    args = parser.parse_args()
    tag = "_matched" if args.match_demographics else ""
    if args.match_language:
        tag += "_lang"
    if args.n_pairs != 50:
        tag += f"_n{args.n_pairs}"

    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = load_rows()
    embeddings = {k: v.float() for k, v in torch.load(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "embeddings_redimnet.pt")).items()}
    gender_enc, lang_enc = build_label_encoders(rows)
    lang_by_path = {}
    for r in rows:
        for role in ("parent", "child"):
            p = r.get(f"{role}_audio_path")
            if p:
                lang_by_path[p] = lang_by_path[norm_path(p)] = (r.get(f"{role}_language_iso") or "").strip()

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
    dedup_pos, dedup_neg = dedupe_positive_scores(all_scores, all_labels, positive_ids)
    dedup_scores = np.concatenate([dedup_pos, dedup_neg])
    dedup_labels = np.concatenate([np.ones(len(dedup_pos)), np.zeros(len(dedup_neg))])
    tau = eer_threshold(dedup_scores, dedup_labels)
    baseline_eer = compute_eer_weighted(dedup_pos, dedup_neg)
    print(f"Baseline zero-shot cosine (ReDimNet, test{tag}): EER={baseline_eer:.4f}, "
          f"decision threshold tau*={tau:.4f} (n_pos={len(dedup_pos)}, n_neg={len(dedup_neg)})")

    path_by_emb_id = {id(v): k for k, v in embeddings.items()}
    rng = np.random.RandomState(args.seed)

    print(f"Loading XTTS-v2 ({TTS_MODEL_NAME}) for zero-shot TTS cloning...")
    from TTS.api import TTS
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tts = TTS(model_name=TTS_MODEL_NAME, progress_bar=False).to(device)

    print("Loading ReDimNet front end for on-the-fly encoding of synthesized audio...")
    frontend = RedimnetFrontend()

    def synth(path):
        """Returns (waveform, language used) for a clip cloned toward path's speaker."""
        text, lang = FIXED_TEXT, FIXED_LANGUAGE
        if args.match_language:
            codes = lang_by_path.get(path, lang_by_path.get(norm_path(path), ""))
            for code in (c.strip() for c in codes.split(",")):
                if code in LANG_TEXT:
                    text, lang = LANG_TEXT[code], code
                    break
        try:
            return synthesize_and_resample(tts, norm_path(path), text, lang), lang
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            if lang == FIXED_LANGUAGE:
                raise
            print(f"  {lang} synthesis failed ({exc}), falling back to English")
            return synthesize_and_resample(tts, norm_path(path)), f"en-fallback-{lang}"

    seen_pids = set()
    unique_pos_idx = []
    for i, pid in enumerate(positive_ids[:len(test_pc)]):
        if pid not in seen_pids:
            seen_pids.add(pid)
            unique_pos_idx.append(i)
    unique_pos_idx = np.array(unique_pos_idx)
    idx = unique_pos_idx[rng.choice(len(unique_pos_idx), size=min(args.n_pairs, len(unique_pos_idx)), replace=False)]
    ev_n, ev_succeeded, ev_score_drops, ev_skipped = 0, 0, [], 0
    ev_trials = []
    print(f"\n--- Evasion attack (TTS cloning): disguising the child in {len(idx)} genuine pairs ---")
    for i, pi in enumerate(idx):
        p = test_pc[pi]
        parent_emb = p["parent_emb"]
        donor_path = path_by_emb_id.get(id(p["neg_child_emb"]))
        if donor_path is None:
            ev_skipped += 1
            continue
        baseline_score = pos_score_all[pi]
        try:
            synthesized, used_lang = synth(donor_path)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            ev_skipped += 1
            continue
        synth_emb = encode_wav(frontend, synthesized)
        _save_audio(synthesized, ("tts_lang" if args.match_language else "tts_en"), "evasion", pi)
        new_score = F.cosine_similarity(parent_emb.unsqueeze(0), synth_emb.unsqueeze(0)).item()
        ev_n += 1
        ev_succeeded += int(new_score < tau)
        ev_score_drops.append(baseline_score - new_score)
        _PER_TRIAL["evasion"].append({"trial_index": int(pi), "baseline_score": float(baseline_score), "score": float(new_score)})
        ev_trials.append({"trial_index": int(pi), "language": used_lang,
                          "score": new_score, "succeeded": bool(new_score < tau)})
        if (i + 1) % 10 == 0:
            print(f"  ...{i + 1}/{len(idx)} genuine pairs processed")

    ev_rate, ev_lo, ev_hi = wilson_ci(ev_succeeded, ev_n)
    ev_mean_drop = float(np.mean(ev_score_drops)) if ev_score_drops else float("nan")
    print(f"\nEvasion (TTS cloning) results: success rate {ev_rate:.3f} "
          f"[{ev_lo:.3f}, {ev_hi:.3f}] ({ev_succeeded}/{ev_n}, {ev_skipped} skipped), "
          f"mean score drop {ev_mean_drop:+.4f}")

    idx2 = rng.choice(len(test_pc), size=min(args.n_pairs, len(test_pc)), replace=False)
    imp_n, imp_succeeded, imp_score_rises, imp_skipped = 0, 0, [], 0
    imp_trials = []
    print(f"\n--- Impersonation attack (TTS cloning): cloning toward the target's voice, {len(idx2)} pairs ---")
    for i, pi in enumerate(idx2):
        p = test_pc[pi]
        parent_emb = p["parent_emb"]
        parent_path = path_by_emb_id.get(id(parent_emb))
        if parent_path is None:
            imp_skipped += 1
            continue
        baseline_score = neg_score_all[pi]
        try:
            synthesized, used_lang = synth(parent_path)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            imp_skipped += 1
            continue
        synth_emb = encode_wav(frontend, synthesized)
        _save_audio(synthesized, ("tts_lang" if args.match_language else "tts_en"), "impersonation", pi)
        new_score = F.cosine_similarity(parent_emb.unsqueeze(0), synth_emb.unsqueeze(0)).item()
        imp_n += 1
        imp_succeeded += int(new_score > tau)
        imp_score_rises.append(new_score - baseline_score)
        _PER_TRIAL["impersonation"].append({"trial_index": int(pi), "baseline_score": float(baseline_score), "score": float(new_score)})
        imp_trials.append({"trial_index": int(pi), "language": used_lang,
                           "score": new_score, "succeeded": bool(new_score > tau)})
        if (i + 1) % 10 == 0:
            print(f"  ...{i + 1}/{len(idx2)} non-kin pairs processed")

    imp_rate, imp_lo, imp_hi = wilson_ci(imp_succeeded, imp_n)
    imp_mean_rise = float(np.mean(imp_score_rises)) if imp_score_rises else float("nan")
    print(f"\nImpersonation (TTS cloning) results: success rate {imp_rate:.3f} "
          f"[{imp_lo:.3f}, {imp_hi:.3f}] ({imp_succeeded}/{imp_n}, {imp_skipped} skipped), "
          f"mean score rise {imp_mean_rise:+.4f}")

    results = {
        "tts_model": TTS_MODEL_NAME,
        "fixed_text": FIXED_TEXT, "fixed_language": FIXED_LANGUAGE,
        "match_language": args.match_language, "n_pairs": args.n_pairs,
        "evasion_trials": ev_trials, "impersonation_trials": imp_trials,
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
    out_path = os.path.join(RESULTS_DIR, f"tts_cloning_attack{tag}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
