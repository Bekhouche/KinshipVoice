"""
Region analysis with every region resampled to the same number of trials.

Usage:
    python src/region_fairness_matched_resample.py [--frontend] [--seed]
"""
import argparse
import json
import os

import numpy as np
import torch

import train as T
from country_regions import region_of
from evaluate import compute_eer_weighted, dedupe_positive_scores
from pairs_dataset import PairSet, build_label_encoders, load_rows
from region_fairness_analysis import build_trials

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")

N_RESAMPLES = 2000
MIN_REGION_TRIALS = 15


def region_pos_neg(scores, labels, region, positive_ids, target_region):
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    region = np.asarray(region)
    positive_ids = np.asarray(positive_ids)
    mask = region == target_region
    pos, neg = dedupe_positive_scores(scores[mask], labels[mask], positive_ids[mask])
    return pos, neg


def resample_eer_distribution(pos, neg, n_pos_target, n_neg_target, n_boot, seed):
    rng = np.random.RandomState(seed)
    eers = []
    for _ in range(n_boot):
        p = pos[rng.randint(0, len(pos), size=n_pos_target)]
        n = neg[rng.randint(0, len(neg), size=n_neg_target)]
        e = compute_eer_weighted(p, n)
        if not np.isnan(e):
            eers.append(e)
    return np.array(eers)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frontend", default="redimnet", choices=["ecapa", "wavlm", "redimnet"])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rows = load_rows()
    embeddings = {k: v.float() for k, v in torch.load(
        os.path.join(CACHE_DIR, f"embeddings_{args.frontend}.pt")).items()}
    T.EMB_DIM = next(iter(embeddings.values())).shape[0]
    gender_enc, lang_enc = build_label_encoders(rows)

    pair_set = PairSet(rows, embeddings, gender_enc, lang_enc, "test", seed=0)
    pairs = pair_set.parent_child_pairs_with_iso(neg_ratio=3, match_demographics=True)
    scores, labels, region, raw_iso, positive_ids = build_trials(pairs)

    region_arr = np.asarray(region)
    from collections import Counter
    region_counts = Counter(region)
    well_powered = [r for r in region_counts if r != "unknown"]

    pools = {}
    for r in well_powered:
        pos, neg = region_pos_neg(scores, labels, region, positive_ids, r)
        if len(pos) >= MIN_REGION_TRIALS and len(neg) >= MIN_REGION_TRIALS:
            pools[r] = (pos, neg)

    if len(pools) < 2:
        print("Not enough well-powered regions to compare.")
        return

    n_pos_target = min(len(p) for p, _ in pools.values())
    n_neg_target = min(len(n) for _, n in pools.values())
    print(f"[{args.frontend}] Common resample size across {len(pools)} regions: "
          f"n_pos={n_pos_target}, n_neg={n_neg_target} (the smallest well-powered region's own counts)")

    results = {"frontend": args.frontend, "n_pos_target": n_pos_target, "n_neg_target": n_neg_target,
               "n_resamples": N_RESAMPLES, "regions": {}}
    summaries = []
    for r, (pos, neg) in sorted(pools.items(), key=lambda kv: -len(kv[1][0])):
        full_eer = compute_eer_weighted(pos, neg)
        dist = resample_eer_distribution(pos, neg, n_pos_target, n_neg_target, N_RESAMPLES, args.seed)
        mean, lo, hi = float(dist.mean()), float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5))
        results["regions"][r] = {
            "n_pos_full": len(pos), "n_neg_full": len(neg), "full_eer": full_eer,
            "resampled_mean_eer": mean, "resampled_ci": [lo, hi],
        }
        summaries.append((r, len(pos), len(neg), full_eer, mean, lo, hi))
        print(f"  {r:<28} full: n_pos={len(pos):>4} n_neg={len(neg):>4} EER={full_eer:.4f}  |  "
              f"resampled to n_pos={n_pos_target}/n_neg={n_neg_target}: "
              f"mean={mean:.4f} [{lo:.4f}, {hi:.4f}]")

    ranked_full = sorted(summaries, key=lambda s: -s[3])
    ranked_resampled = sorted(summaries, key=lambda s: -s[4])
    print("\nRanking by full-sample EER (worst first):", [s[0] for s in ranked_full])
    print("Ranking by resampled (matched-size) mean EER (worst first):", [s[0] for s in ranked_resampled])
    results["ranking_full_worst_first"] = [s[0] for s in ranked_full]
    results["ranking_resampled_worst_first"] = [s[0] for s in ranked_resampled]

    out_path = os.path.join(RESULTS_DIR, f"region_fairness_matched_resample_{args.frontend}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
