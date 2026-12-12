"""
How many positives of each split have at least one matched negative.

Usage:
    python src/primary_protocol_feasibility.py
"""
import json
import os

import numpy as np

from pairs_dataset import PARENT_CHILD_TYPES, iso_demographics_match, load_rows, norm_gender

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main():
    rows = load_rows()
    pc_rows = [r for r in rows if r["pair_type"] in PARENT_CHILD_TYPES]

    results = {}
    for split in ("train", "val", "test"):
        split_rows = [r for r in pc_rows if r["split"] == split]
        by_group = {}
        for r in split_rows:
            key = (r["pair_type"], norm_gender(r["child_gender"]))
            by_group.setdefault(key, []).append(r)

        n_self_mismatch = 0
        counts_self_matched = []  # eligible-negative counts, self-matched positives only
        for r in split_rows:
            key = (r["pair_type"], norm_gender(r["child_gender"]))
            if not iso_demographics_match(r, "parent", r, "child"):
                # Self-mismatched positives (peer-review-flagged asymmetry,
                # fixed 2026-08-16): excluded before candidate counting even
                # starts, since they can never be eligible under the fixed
                # protocol regardless of how many candidates exist. Counted
                # separately from "zero eligible negatives" below, since
                # these are two different exclusion reasons.
                n_self_mismatch += 1
                continue
            n_full = sum(
                1 for cand in by_group[key]
                if cand["family_id"] != r["family_id"]
                and iso_demographics_match(r, "parent", cand, "child")
            )
            counts_self_matched.append(n_full)

        counts_self_matched = np.array(counts_self_matched) if counts_self_matched else np.array([0.0])
        n_total = len(split_rows)
        zero_elig_of_self_matched = float((counts_self_matched == 0).mean())
        overall_excluded_fraction = (n_self_mismatch + (counts_self_matched == 0).sum()) / n_total
        entry = {
            "n_positive_rows": n_total,
            "n_self_mismatch_excluded": n_self_mismatch,
            "self_mismatch_fraction": float(n_self_mismatch / n_total),
            "zero_eligible_fraction_of_self_matched": zero_elig_of_self_matched,
            "overall_excluded_fraction": float(overall_excluded_fraction),
            "mean_eligible": float(counts_self_matched.mean()),
            "median_eligible": float(np.median(counts_self_matched)),
            "fraction_with_ge1": float((counts_self_matched >= 1).mean()),
            "fraction_with_ge3": float((counts_self_matched >= 3).mean()),
            "fraction_with_ge5": float((counts_self_matched >= 5).mean()),
        }
        results[split] = entry
        print(f"[{split}] n={entry['n_positive_rows']} | "
              f"self-mismatch-excluded={entry['self_mismatch_fraction']:.1%} | "
              f"zero-eligible-of-self-matched={entry['zero_eligible_fraction_of_self_matched']:.1%} | "
              f"OVERALL excluded={entry['overall_excluded_fraction']:.1%} | "
              f"mean={entry['mean_eligible']:.2f} | median={entry['median_eligible']:.0f} | "
              f">=1: {entry['fraction_with_ge1']:.1%} | >=3: {entry['fraction_with_ge3']:.1%} | "
              f">=5: {entry['fraction_with_ge5']:.1%}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "primary_protocol_feasibility.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
