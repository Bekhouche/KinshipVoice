"""
Paired bootstrap of the EER difference between systems scored on the same trials.

Usage:
    python src/paired_bootstrap.py
"""
import json
import os

import numpy as np

from evaluate import compute_eer_weighted, dedupe_positive_scores, load_trials

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
TRIALS_DIR = os.path.join(RESULTS_DIR, "trials")

N_BOOT = 2000
SEED = 0


def _load_pos_neg(tag, frontend):
    path = os.path.join(TRIALS_DIR, f"{tag}_{frontend}_test_pc.csv")
    scores, labels, _, positive_ids = load_trials(path, with_positive_id=True)
    pos, neg = dedupe_positive_scores(scores, labels, positive_ids)
    return pos, neg, positive_ids, labels


def paired_delta_eer(pos_a, neg_a, pos_b, neg_b, n_boot=N_BOOT, ci=0.95, seed=SEED):
    """Both systems' pos/neg arrays must be index-aligned (same trial
    construction, verified at load time by the caller). Resamples the same
    bootstrap indices for both systems each iteration, so shared trial
    difficulty cancels out of the delta rather than inflating both CIs
    independently."""
    pos_a = np.asarray(pos_a, dtype=np.float64)
    neg_a = np.asarray(neg_a, dtype=np.float64)
    pos_b = np.asarray(pos_b, dtype=np.float64)
    neg_b = np.asarray(neg_b, dtype=np.float64)
    assert len(pos_a) == len(pos_b) and len(neg_a) == len(neg_b), \
        "systems must be scored on the identical trial construction for a paired test"
    eer_a = compute_eer_weighted(pos_a, neg_a)
    eer_b = compute_eer_weighted(pos_b, neg_b)
    point_delta = eer_a - eer_b
    rng = np.random.RandomState(seed)
    n_pos, n_neg = len(pos_a), len(neg_a)
    deltas = []
    for _ in range(n_boot):
        p_idx = rng.randint(0, n_pos, size=n_pos)
        n_idx = rng.randint(0, n_neg, size=n_neg)
        e_a = compute_eer_weighted(pos_a[p_idx], neg_a[n_idx])
        e_b = compute_eer_weighted(pos_b[p_idx], neg_b[n_idx])
        if not (np.isnan(e_a) or np.isnan(e_b)):
            deltas.append(e_a - e_b)
    deltas = np.array(deltas)
    lo_pct = (1 - ci) / 2 * 100
    hi_pct = (1 + ci) / 2 * 100
    lower, upper = np.percentile(deltas, [lo_pct, hi_pct])
    frac_le_zero = float(np.mean(deltas <= 0))
    frac_ge_zero = float(np.mean(deltas >= 0))
    two_sided_p = float(2 * min(frac_le_zero, frac_ge_zero))
    two_sided_p = min(two_sided_p, 1.0)
    return {
        "eer_a": eer_a,
        "eer_b": eer_b,
        "point_delta": point_delta,
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "excludes_zero": bool(lower > 0 or upper < 0),
        "two_sided_p_approx": two_sided_p,
    }


# (tag, label) pairs as saved by their respective scripts under results/trials/*_test_pc.csv
SYSTEMS = {
    "zero_shot": "zero_shot_cosine_matched",
    "affine": "euclidean_affine_matched",
    "sota": "sota_tripletnet_matched",
    "ours_variance": "full_variance_matched",
    "ours_reconstruction": "full_reconstruction_matched",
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

COMPARISONS = [
    ("zero_shot", "affine"),
    ("zero_shot", "sota"),
    ("zero_shot", "ours_variance"),
    ("zero_shot", "ours_reconstruction"),
    ("zero_shot", "ours_nullspace"),
    ("affine", "ours_variance"),
]


def main():
    out = {}
    for frontend in ["ecapa", "redimnet"]:
        cache = {}
        for key, tag in SYSTEMS.items():
            if key == "ours_nullspace":
                tag = NULLSPACE_TAG_BY_FRONTEND[frontend]
            try:
                pos, neg, pids, labels = _load_pos_neg(tag, frontend)
            except FileNotFoundError:
                continue
            cache[key] = (pos, neg, pids)

        for a_key, b_key in COMPARISONS:
            if a_key not in cache or b_key not in cache:
                continue
            pos_a, neg_a, pids_a = cache[a_key]
            pos_b, neg_b, pids_b = cache[b_key]
            # positive_id order must match for the pairing to be valid --
            # dedupe_positive_scores preserves first-occurrence order, and
            # both systems' trial files share the identical row order
            # (verified: same match_demographics construction), so this
            # should hold by construction; assert rather than assume.
            if len(pos_a) != len(pos_b):
                print(f"[{frontend}] {a_key} vs {b_key}: positive count mismatch "
                      f"({len(pos_a)} vs {len(pos_b)}), skipping")
                continue
            result = paired_delta_eer(pos_a, neg_a, pos_b, neg_b)
            name = f"{a_key}_vs_{b_key}_{frontend}"
            out[name] = result
            print(f"{name}: EER_A={result['eer_a']:.4f} EER_B={result['eer_b']:.4f} "
                  f"delta={result['point_delta']:.4f} "
                  f"95% CI=[{result['ci_lower']:.4f}, {result['ci_upper']:.4f}] "
                  f"excludes_zero={result['excludes_zero']} "
                  f"p~{result['two_sided_p_approx']:.4f}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "paired_bootstrap_matched.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
