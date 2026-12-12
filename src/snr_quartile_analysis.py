"""
Zero-shot EER by SNR quartile of the test trials.

Usage:
    python src/snr_quartile_analysis.py [--neg-ratio] [--match-demographics]
"""
import argparse
import csv
import json
import os

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from audio_diversity_stats import frame_energy_snr_db
from evaluate import (bootstrap_eer_ci, bootstrap_eer_ci_weighted, compute_eer,
                       compute_eer_weighted, dedupe_positive_scores)
from pairs_dataset import PairSet, build_label_encoders, load_rows
import train as T

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def snr_cache_for(paths):
    cache = {}
    for i, rel_path in enumerate(paths):
        # CSV paths use Windows backslash separators, which os.path.join
        # silently fails to resolve on Linux (see diarization_audit.py's
        # identical fix).
        full_path = os.path.join(ROOT, rel_path.replace("\\", "/"))
        if not os.path.exists(full_path):
            continue
        wav, sr = sf.read(full_path, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        cache[rel_path] = frame_energy_snr_db(wav, sr)
        if (i + 1) % 500 == 0:
            print(f"  ...SNR computed for {i + 1}/{len(paths)} clips")
    return cache


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--neg-ratio", type=int, default=1)
    parser.add_argument("--match-demographics", action="store_true")
    args = parser.parse_args()
    tag = "snr_quartile_analysis_matched" if args.match_demographics else "snr_quartile_analysis"

    rows = load_rows()
    T.set_seed(0)
    embeddings = T.load_embeddings("redimnet")
    T.EMB_DIM = next(iter(embeddings.values())).shape[0]
    gender_enc, lang_enc = build_label_encoders(rows)

    test_set = PairSet(rows, embeddings, gender_enc, lang_enc, "test", seed=0)
    test_pc = test_set.parent_child_pairs(neg_ratio=args.neg_ratio, match_demographics=args.match_demographics)
    print(f"{len(test_pc)} test parent-child pairs")

    split_rows = rows

    all_paths = set()
    for r in split_rows:
        if r["parent_audio_path"]:
            all_paths.add(r["parent_audio_path"])
        if r["child_audio_path"]:
            all_paths.add(r["child_audio_path"])
    print(f"Computing SNR proxy for {len(all_paths)} unique clips (reused from audio_diversity_stats.py)...")
    snr_cache = snr_cache_for(sorted(all_paths))

    parent_emb = torch.stack([p["parent_emb"] for p in test_pc])
    child_emb = torch.stack([p["child_emb"] for p in test_pc])
    neg_child_emb = torch.stack([p["neg_child_emb"] for p in test_pc])
    pos_scores = F.cosine_similarity(parent_emb, child_emb, dim=-1).numpy()
    neg_scores = F.cosine_similarity(parent_emb, neg_child_emb, dim=-1).numpy()
    scores = np.concatenate([pos_scores, neg_scores])
    labels = np.concatenate([np.ones(len(test_pc)), np.zeros(len(test_pc))])
    # match_demographics's up-to-neg_ratio-per-positive sampling duplicates a
    # positive's row once per sampled negative -- positive_id lets each
    # quartile's EER dedupe those duplicates instead of over-weighting FRR by
    # a positive's matched-negative-pool size (the same fix compute_eer_weighted
    # already applies to every headline table).
    positive_ids = np.array([p["positive_id"] for p in test_pc] * 2)

    # Per-trial SNR: the weaker (lower) of the trial's two clips, using the
    # rows' actual audio paths via PairSet's internal filtering (paths are
    # embedded objects, not strings, so we re-derive them from the original
    # splits CSV by rebuilding PairSet's row list directly).
    pc_rows = [r for r in split_rows if r["split"] == "test" and r["pair_type"] in
               {"Father-Son", "Father-Daughter", "Mother-Son", "Mother-Daughter"}
               and r["parent_audio_path"] in embeddings and r["child_audio_path"] in embeddings]
    by_group = {}
    for r in pc_rows:
        key = (r["pair_type"], (r["child_gender"] or "").strip().lower())
        by_group.setdefault(key, []).append(r)

    # Re-derive the same negative-sampling draw PairSet used, by re-running
    # PairSet with an identical seed and reading its internal row order --
    # simplest robust way: recompute snr per trial straight from test_pc's
    # underlying rows is not directly available (embeddings, not paths, are
    # stored there), so instead pair every embedding tensor back to its
    # source audio path via a reverse lookup built once.
    path_by_emb_id = {id(v): k for k, v in embeddings.items()}
    pos_snr = np.array([
        min(snr_cache.get(path_by_emb_id.get(id(p["parent_emb"])), np.nan),
            snr_cache.get(path_by_emb_id.get(id(p["child_emb"])), np.nan))
        for p in test_pc
    ])
    neg_snr = np.array([
        min(snr_cache.get(path_by_emb_id.get(id(p["parent_emb"])), np.nan),
            snr_cache.get(path_by_emb_id.get(id(p["neg_child_emb"])), np.nan))
        for p in test_pc
    ])
    trial_snr = np.concatenate([pos_snr, neg_snr])

    valid = ~np.isnan(trial_snr)
    scores, labels, trial_snr = scores[valid], labels[valid], trial_snr[valid]
    positive_ids = positive_ids[valid]
    print(f"{valid.sum()}/{len(valid)} trials have a resolvable SNR value")

    quartile_edges = np.percentile(trial_snr, [25, 50, 75])
    quartile = np.digitize(trial_snr, quartile_edges)  # 0=lowest, 3=highest

    results = {}
    for q in range(4):
        mask = quartile == q
        pos_q, neg_q = dedupe_positive_scores(scores[mask], labels[mask], positive_ids[mask])
        n_pos, n_neg = len(pos_q), len(neg_q)
        if n_pos < 15 or n_neg < 15:
            print(f"Q{q+1}: too few trials (n_pos={n_pos}, n_neg={n_neg}), skipping")
            continue
        point, lo, hi = bootstrap_eer_ci_weighted(pos_q, neg_q, n_boot=2000, seed=0)
        snr_range = (trial_snr[mask].min(), trial_snr[mask].max())
        print(f"Q{q+1} (SNR {snr_range[0]:.1f}-{snr_range[1]:.1f} dB): EER={point:.4f} "
              f"[{lo:.4f}, {hi:.4f}] (n_pos={n_pos}, n_neg={n_neg})")
        results[f"Q{q+1}"] = {
            "eer": point, "ci": [lo, hi], "n_pos": n_pos, "n_neg": n_neg,
            "snr_min": float(snr_range[0]), "snr_max": float(snr_range[1]),
        }

    pos_all, neg_all = dedupe_positive_scores(scores, labels, positive_ids)
    overall_eer = compute_eer_weighted(pos_all, neg_all)
    print(f"Overall (all valid trials): EER={overall_eer:.4f}")
    results["overall"] = {"eer": overall_eer, "n_trials": int(len(scores)),
                           "n_pos": len(pos_all), "n_neg": len(neg_all)}

    out_path = os.path.join(RESULTS_DIR, f"{tag}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
