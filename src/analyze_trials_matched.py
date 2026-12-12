"""
Primary protocol: bootstrap confidence intervals and per-relation EER of every system
from the per-trial scores (results/eer_cis_matched.json).

Usage:
    python src/analyze_trials_matched.py
"""
import json
import os

import numpy as np

from evaluate import bootstrap_eer_ci_weighted, compute_eer_weighted, dedupe_positive_scores, load_trials

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
TRIALS_DIR = os.path.join(RESULTS_DIR, "trials")

PC_TYPES = ["Father-Son", "Father-Daughter", "Mother-Son", "Mother-Daughter"]

SYSTEMS = [
    ("Zero-shot cosine (ECAPA)", "zero_shot_cosine_matched", "ecapa"),
    ("Zero-shot cosine (ReDimNet)", "zero_shot_cosine_matched", "redimnet"),
    ("Sun et al. TripletNet, reproduced (ECAPA)", "sota_tripletnet_matched", "ecapa"),
    ("Sun et al. TripletNet, reproduced (ReDimNet)", "sota_tripletnet_matched", "redimnet"),
    ("Euclidean asymmetric affine (ECAPA)", "euclidean_affine_matched", "ecapa"),
    ("Euclidean asymmetric affine (ReDimNet)", "euclidean_affine_matched", "redimnet"),
    ("Ours: disentangle+hyperbolic, reconstruction (ECAPA)", "full_reconstruction_matched", "ecapa"),
    ("Ours: disentangle+hyperbolic, variance+scale (ECAPA)", "full_variance_matched", "ecapa"),
    ("Ours: disentangle+hyperbolic, reconstruction (ReDimNet)", "full_reconstruction_matched", "redimnet"),
    ("Ours: disentangle+hyperbolic, variance+scale (ReDimNet)", "full_variance_matched", "redimnet"),
    # The null-space variant's val-selected iteration count differs by front
    # end (ECAPA=30, ReDimNet=15 -- see train_nullspace.py's tag logic, which
    # only appends "_iter{N}" for non-default N, so ReDimNet's selected point
    # happens to be the untagged default file while ECAPA's is not).
    ("Ours: null-space projection + hyperbolic (ECAPA)", "full_nullspace_matched_iter30", "ecapa"),
    ("Ours: null-space projection + hyperbolic (ReDimNet)", "full_nullspace_matched", "redimnet"),
]


def main():
    all_results = {}
    for label, tag, frontend in SYSTEMS:
        path = os.path.join(TRIALS_DIR, f"{tag}_{frontend}_test_pc.csv")
        if not os.path.exists(path):
            print(f"[skip] {label}: no trial file at {path}")
            continue
        scores, labels, pair_types, positive_ids = load_trials(path, with_positive_id=True)
        if positive_ids is None:
            print(f"[skip] {label}: trial file has no positive_id column -- "
                  f"regenerate it with the current scripts before running this analysis")
            continue
        pos_scores, neg_scores = dedupe_positive_scores(scores, labels, positive_ids)
        point, lo, hi = bootstrap_eer_ci_weighted(pos_scores, neg_scores, n_boot=2000, seed=0)
        entry = {
            "label": label, "test_eer": point, "ci_lower": lo, "ci_upper": hi,
            "n_unique_positives": len(pos_scores), "n_negatives": len(neg_scores),
        }
        print(f"{label}: EER={point:.4f} 95% CI=[{lo:.4f}, {hi:.4f}] "
              f"(n_pos={len(pos_scores)}, n_neg={len(neg_scores)})")

        per_relation = {}
        if pair_types is not None:
            pair_types = np.asarray(pair_types)
            # A single (parent_audio_path, child_audio_path) pair in the
            # source CSV is labeled with two conflicting pair_types (row
            # indices 179/180, "Mother-Daughter" vs "Father-Daughter" for the
            # same audio -- a genuine annotation duplicate/error, not a code
            # bug; see the paper's Known Limitations). Left as-is, that one
            # positive_id would be double-counted once per relation bucket,
            # so per-relation n_pos summed to one more than the global
            # unique-positive count. Fixed by assigning each unique
            # positive_id to exactly the first relation bucket (in PC_TYPES
            # order) it appears under, so per-relation counts always sum to
            # the global count.
            first_rel_for_id = {}
            for pid, rel in zip(positive_ids, pair_types):
                if pid not in first_rel_for_id:
                    first_rel_for_id[pid] = rel
            assigned_rel = np.array([first_rel_for_id[pid] for pid in positive_ids])
            for rel in PC_TYPES:
                mask = (pair_types == rel) & (assigned_rel == rel)
                rel_pos, rel_neg = dedupe_positive_scores(
                    scores[mask], labels[mask], [pid for pid, m in zip(positive_ids, mask) if m])
                if len(rel_pos) < 4 or len(rel_neg) < 4:
                    per_relation[rel] = {"eer": float("nan"), "n_pos": len(rel_pos), "n_neg": len(rel_neg)}
                    continue
                rel_eer = compute_eer_weighted(rel_pos, rel_neg)
                per_relation[rel] = {"eer": rel_eer, "n_pos": len(rel_pos), "n_neg": len(rel_neg)}
                print(f"    {rel}: EER={rel_eer:.4f} (n_pos={len(rel_pos)}, n_neg={len(rel_neg)})")
            assert sum(v["n_pos"] for v in per_relation.values()) == len(pos_scores), (
                "per-relation n_pos must sum to the global unique-positive count")
        entry["per_relation"] = per_relation
        all_results[f"{tag}_{frontend}"] = entry

    out_path = os.path.join(RESULTS_DIR, "eer_cis_matched.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
