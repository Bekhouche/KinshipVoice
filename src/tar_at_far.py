"""
True accept rate at fixed false accept rates (1%, 5%, 10%) for every system.

Usage:
    python src/tar_at_far.py
"""
import json
import os

import numpy as np

from evaluate import dedupe_positive_scores, load_trials

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
TRIALS_DIR = os.path.join(RESULTS_DIR, "trials")

FAR_POINTS = [0.01, 0.05, 0.10]

SYSTEMS = {
    "zero_shot": "zero_shot_cosine_matched",
    "affine": "euclidean_affine_matched",
    "sota": "sota_tripletnet_matched",
    "ours_reconstruction": "full_reconstruction_matched",
    "ours_variance": "full_variance_matched",
    "ours_nullspace": "full_nullspace_matched",
}

# The null-space variant's val-selected iteration count differs by front end
# (ECAPA=30, ReDimNet=5 -- see train_nullspace.py's tag logic, which only
# appends "_iter{N}" for non-default N), so its trial file isn't named like
# every other system's. Override per front end here rather than relying on
# SYSTEMS["ours_nullspace"]'s default (iteration=15) tag, which silently
# points at an unselected sweep point once the sweep itself re-runs iter=15.
NULLSPACE_TAG_BY_FRONTEND = {
    "ecapa": "full_nullspace_matched_iter30",
    "redimnet": "full_nullspace_matched",  # iteration=15 is the default (untagged) filename
}


def tar_at_far(pos_scores, neg_scores, far_points):
    """threshold(FAR=x) = the negative of rank floor(x * n_neg) from the top, counted
    from 0 (negatives sorted ascending). Without ties, floor(x * n_neg) + 1
    negatives score at or above it, slightly more than an x-fraction (10 of
    901 at FAR=1%);
    TAR(x) = fraction of unique positives at or above that same threshold."""
    pos = np.sort(np.asarray(pos_scores, dtype=np.float64))
    neg = np.sort(np.asarray(neg_scores, dtype=np.float64))
    n_neg = len(neg)
    out = {}
    for far in far_points:
        k = int(np.floor(far * n_neg))
        k = max(0, min(k, n_neg - 1))
        threshold = neg[n_neg - 1 - k]
        tar = float(np.mean(pos >= threshold))
        out[far] = {"threshold": float(threshold), "tar": tar}
    return out


def main():
    out = {}
    for frontend in ["ecapa", "redimnet"]:
        for key, tag in SYSTEMS.items():
            if key == "ours_nullspace":
                tag = NULLSPACE_TAG_BY_FRONTEND[frontend]
            path = os.path.join(TRIALS_DIR, f"{tag}_{frontend}_test_pc.csv")
            if not os.path.exists(path):
                continue
            scores, labels, _, positive_ids = load_trials(path, with_positive_id=True)
            pos, neg = dedupe_positive_scores(scores, labels, positive_ids)
            result = tar_at_far(pos, neg, FAR_POINTS)
            name = f"{key}_{frontend}"
            out[name] = {"n_pos": len(pos), "n_neg": len(neg),
                         "tar_at_far": {str(far): v for far, v in result.items()}}
            far_str = ", ".join(f"TAR@FAR={far:.0%}={v['tar']:.3f}" for far, v in result.items())
            print(f"{name} (n_pos={len(pos)}, n_neg={len(neg)}): {far_str}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "tar_at_far_matched.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
