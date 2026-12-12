"""
Metadata-only baseline: scores a trial by whether the two speakers share their
country and their language, with no audio.

Usage:
    python src/demographics_baseline.py
"""
import os

import numpy as np

from evaluate import compute_eer, save_trials
from pairs_dataset import PairSet, build_label_encoders, load_rows

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")


def score_language_country(pairs):
    """+1 if parent/child country match, +1 if parent/child language match
    -- a 3-level score {0, 1, 2} with no audio content whatsoever."""
    pos_scores, neg_scores = [], []
    for p in pairs:
        pos = int(p["parent_language"] == p["child_language"]) + int(p["parent_country"] == p["child_country"])
        neg = int(p["parent_language"] == p["neg_child_language"]) + int(p["parent_country"] == p["neg_child_country"])
        pos_scores.append(pos)
        neg_scores.append(neg)
    scores = np.array(pos_scores + neg_scores, dtype=float)
    labels = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    return scores, labels


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = load_rows()
    gender_enc, lang_enc = build_label_encoders(rows)

    # Only used to filter to rows with cached audio, matching every other
    # system's trial population -- content is never read.
    import torch
    embeddings = {k: v for k, v in torch.load(os.path.join(CACHE_DIR, "embeddings_ecapa.pt")).items()}

    results = {}
    for split_name in ("val", "test"):
        pair_set = PairSet(rows, embeddings, gender_enc, lang_enc, split_name, seed=0)
        pairs = pair_set.parent_child_pairs_with_meta(neg_ratio=1)
        scores, labels = score_language_country(pairs)
        eer = compute_eer(scores, labels)
        results[f"{split_name}_pc_eer"] = eer
        print(f"{split_name} parent-child strict-KV EER (demographics-only, country+language match): {eer:.4f}")

        pair_types = [p["pair_type"] for p in pairs] * 2
        save_trials(
            os.path.join(RESULTS_DIR, "trials", f"demographics_only_ecapa_{split_name}_pc.csv"),
            scores, labels, pair_types=pair_types,
        )

        n_pos_country_match = sum(p["parent_country"] == p["child_country"] for p in pairs)
        n_neg_country_match = sum(p["parent_country"] == p["neg_child_country"] for p in pairs)
        print(f"  positive-pair country match rate: {n_pos_country_match / len(pairs):.3f}  "
              f"negative-pair country match rate: {n_neg_country_match / len(pairs):.3f}")

    import json
    with open(os.path.join(RESULTS_DIR, "demographics_only.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {os.path.join(RESULTS_DIR, 'demographics_only.json')}")


if __name__ == "__main__":
    main()
