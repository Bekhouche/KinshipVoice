"""
Legacy protocol: bootstrap confidence intervals and per-relation EER of every system
from the per-trial scores (results/trial_analysis.json).

Usage:
    python src/analyze_trials.py
"""
import json
import os

from evaluate import bootstrap_eer_ci, compute_eer, load_trials

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
TRIALS_DIR = os.path.join(RESULTS_DIR, "trials")

PC_TYPES = ["Father-Son", "Father-Daughter", "Mother-Son", "Mother-Daughter"]

# (label used in the paper Table full-comparison, trial-file tag, frontend)
SYSTEMS = [
    ("Zero-shot cosine (ECAPA)", "zero_shot_cosine", "ecapa"),
    ("Zero-shot cosine (ReDimNet)", "zero_shot_cosine", "redimnet"),
    ("Sun et al. TripletNet, reproduced (ECAPA)", "sota_tripletnet", "ecapa"),
    ("Sun et al. TripletNet, reproduced (ReDimNet)", "sota_tripletnet", "redimnet"),
    ("Euclidean asymmetric affine (ECAPA)", "euclidean_affine", "ecapa"),
    ("Euclidean asymmetric affine (ReDimNet)", "euclidean_affine", "redimnet"),
    ("Ours: disentangle+hyperbolic, reconstruction (ECAPA)", "full_reconstruction", "ecapa"),
    ("Ours: disentangle+hyperbolic, variance+scale (ECAPA)", "full_variance", "ecapa"),
    ("Ours: disentangle+hyperbolic, reconstruction (ReDimNet)", "full_reconstruction", "redimnet"),
    ("Ours: disentangle+hyperbolic, variance+scale (ReDimNet)", "full_variance", "redimnet"),
    ("Ours: null-space projection + hyperbolic (ECAPA)", "full_nullspace", "ecapa"),
    ("Ours: null-space projection + hyperbolic (ReDimNet)", "full_nullspace", "redimnet"),
]


def main():
    all_results = {}
    for label, tag, frontend in SYSTEMS:
        path = os.path.join(TRIALS_DIR, f"{tag}_{frontend}_test_pc.csv")
        if not os.path.exists(path):
            print(f"[skip] {label}: no trial file at {path}")
            continue
        scores, labels, pair_types = load_trials(path)

        point, lo, hi = bootstrap_eer_ci(scores, labels, n_boot=2000, seed=0)
        entry = {"test_eer": point, "ci_lower": lo, "ci_upper": hi, "n_trials": len(scores)}
        print(f"{label}: EER={point:.4f} 95% CI=[{lo:.4f}, {hi:.4f}] (n={len(scores)})")

        per_relation = {}
        if pair_types is not None:
            for rel in PC_TYPES:
                mask = [i for i, pt in enumerate(pair_types) if pt == rel]
                if len(mask) < 4:
                    per_relation[rel] = {"eer": float("nan"), "n": len(mask)}
                    continue
                rel_scores = scores[mask]
                rel_labels = labels[mask]
                rel_eer = compute_eer(rel_scores, rel_labels)
                per_relation[rel] = {"eer": rel_eer, "n": len(mask)}
                print(f"    {rel}: EER={rel_eer:.4f} (n={len(mask)})")
        entry["per_relation"] = per_relation
        all_results[f"{tag}_{frontend}"] = entry

    out_path = os.path.join(RESULTS_DIR, "trial_analysis.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
