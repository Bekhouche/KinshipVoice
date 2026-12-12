"""
Legacy protocol: zero-shot EER within trials whose speakers share country and
language, where the metadata shortcut carries no information.

Usage:
    python src/stratified_analysis.py [--frontend]
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from evaluate import bootstrap_eer_ci, compute_eer
from pairs_dataset import PairSet, build_label_encoders, load_rows

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")


def build_trials(pairs):
    """Zero-shot cosine scores plus trial-aligned country/language match
    flags, in the identical [pos; neg] concatenation order score_pc uses."""
    parent_emb = torch.stack([p["parent_emb"] for p in pairs])
    child_emb = torch.stack([p["child_emb"] for p in pairs])
    neg_child_emb = torch.stack([p["neg_child_emb"] for p in pairs])

    pos_scores = F.cosine_similarity(parent_emb, child_emb, dim=-1).numpy()
    neg_scores = F.cosine_similarity(parent_emb, neg_child_emb, dim=-1).numpy()
    scores = np.concatenate([pos_scores, neg_scores])
    labels = np.concatenate([np.ones(len(pairs)), np.zeros(len(pairs))])

    pos_country_match = np.array([p["parent_country"] == p["child_country"] for p in pairs])
    neg_country_match = np.array([p["parent_country"] == p["neg_child_country"] for p in pairs])
    country_match = np.concatenate([pos_country_match, neg_country_match])

    pos_lang_match = np.array([p["parent_language"] == p["child_language"] for p in pairs])
    neg_lang_match = np.array([p["parent_language"] == p["neg_child_language"] for p in pairs])
    lang_match = np.concatenate([pos_lang_match, neg_lang_match])

    return scores, labels, country_match, lang_match


def safe_eer(scores, labels, min_per_class=15):
    n_pos, n_neg = int((labels == 1).sum()), int((labels == 0).sum())
    if n_pos < min_per_class or n_neg < min_per_class:
        return float("nan"), float("nan"), float("nan"), n_pos, n_neg
    point, lo, hi = bootstrap_eer_ci(scores, labels, n_boot=2000, seed=0)
    return point, lo, hi, n_pos, n_neg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frontend", required=True, choices=["ecapa", "wavlm", "redimnet"])
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = load_rows()
    embeddings = {k: v.float() for k, v in torch.load(
        os.path.join(CACHE_DIR, f"embeddings_{args.frontend}.pt")).items()}
    gender_enc, lang_enc = build_label_encoders(rows)

    results = {"frontend": args.frontend}
    for split in ("val", "test"):
        pair_set = PairSet(rows, embeddings, gender_enc, lang_enc, split, seed=0)
        pairs = pair_set.parent_child_pairs(neg_ratio=1)
        scores, labels, country_match, lang_match = build_trials(pairs)

        overall_eer = compute_eer(scores, labels)
        same_mask = country_match & lang_match
        diff_mask = ~same_mask

        same_eer, same_lo, same_hi, same_pos, same_neg = safe_eer(scores[same_mask], labels[same_mask])
        diff_eer, diff_lo, diff_hi, diff_pos, diff_neg = safe_eer(scores[diff_mask], labels[diff_mask])

        print(f"[{args.frontend}] {split}: overall EER={overall_eer:.4f} (n={len(scores)}) | "
              f"same-country&language EER={same_eer:.4f} [{same_lo:.4f},{same_hi:.4f}] "
              f"(n_pos={same_pos}, n_neg={same_neg}) | "
              f"different EER={diff_eer:.4f} [{diff_lo:.4f},{diff_hi:.4f}] "
              f"(n_pos={diff_pos}, n_neg={diff_neg})")

        results[split] = {
            "overall_eer": overall_eer, "n_trials": len(scores),
            "same_country_language_eer": same_eer, "same_country_language_ci": [same_lo, same_hi],
            "same_country_language_n_pos": same_pos, "same_country_language_n_neg": same_neg,
            "different_eer": diff_eer, "different_ci": [diff_lo, diff_hi],
            "different_n_pos": diff_pos, "different_n_neg": diff_neg,
        }

    out_path = os.path.join(RESULTS_DIR, f"stratified_zero_shot_{args.frontend}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
