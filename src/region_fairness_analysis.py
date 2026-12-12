"""
Zero-shot (or Euclidean affine) EER by world region of the child.

Usage:
    python src/region_fairness_analysis.py [--frontend] [--split] [--config] [--affine-epochs] [--affine-lr] [--seed] [--neg-ratio] [--match-demographics]
"""
import argparse
import json
import os
from collections import Counter

import torch
import torch.nn.functional as F

import train as T
from country_regions import REGION_UNKNOWN, region_of
from evaluate import (bootstrap_eer_ci, bootstrap_eer_ci_weighted, compute_eer,
                       compute_eer_weighted, dedupe_positive_scores)
from pairs_dataset import PairSet, build_label_encoders, load_rows

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")

MIN_PER_CLASS = 15  # same threshold stratified_analysis.py uses before trusting an EER number


def build_trials(pairs, affine_model=None):
    """Scores (zero-shot cosine, or Euclidean-affine-projected cosine if
    affine_model is given) plus trial-aligned child-region labels and
    positive_id, in the identical [pos; neg] concatenation order every other
    scoring function in this repo uses. positive_id is needed because
    match_demographics's up-to-neg_ratio-per-positive sampling duplicates a
    positive's row once per sampled negative -- a positive with 3 eligible
    negatives would otherwise be triple-counted within whichever region
    bucket its own (invariant across those 3 duplicates) child region falls
    into, the same duplicated-positive bug the headline tables' weighted EER
    already fixes (evaluate.py's compute_eer_weighted)."""
    parent_emb = torch.stack([p["parent_emb"] for p in pairs])
    child_emb = torch.stack([p["child_emb"] for p in pairs])
    neg_child_emb = torch.stack([p["neg_child_emb"] for p in pairs])

    with torch.no_grad():
        if affine_model is not None:
            parent_emb = affine_model.affine(parent_emb)
        pos_scores = F.cosine_similarity(parent_emb, child_emb, dim=-1).numpy()
        neg_scores = F.cosine_similarity(parent_emb, neg_child_emb, dim=-1).numpy()
    scores = list(pos_scores) + list(neg_scores)
    labels = [1] * len(pairs) + [0] * len(pairs)

    pos_region = [region_of(p["child_country_iso"]) for p in pairs]
    neg_region = [region_of(p["neg_child_country_iso"]) for p in pairs]
    region = pos_region + neg_region

    raw_iso = [p["child_country_iso"] for p in pairs] + [p["neg_child_country_iso"] for p in pairs]
    positive_ids = [p["positive_id"] for p in pairs] * 2
    return scores, labels, region, raw_iso, positive_ids


def safe_eer(scores, labels, positive_ids):
    """Dedupes positives (by positive_id) before computing FRR, exactly like
    evaluate.py's compute_eer_weighted/dedupe_positive_scores -- necessary
    whenever neg_ratio>1 duplicates a positive's row once per sampled
    negative; a no-op when neg_ratio==1 (every positive already appears
    once)."""
    import numpy as np
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    pos_scores, neg_scores = dedupe_positive_scores(scores, labels, positive_ids)
    n_pos, n_neg = len(pos_scores), len(neg_scores)
    if n_pos < MIN_PER_CLASS or n_neg < MIN_PER_CLASS:
        return float("nan"), float("nan"), float("nan"), n_pos, n_neg
    point, lo, hi = bootstrap_eer_ci_weighted(pos_scores, neg_scores, n_boot=2000, seed=0)
    return point, lo, hi, n_pos, n_neg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frontend", required=True, choices=["ecapa", "wavlm", "redimnet"])
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--config", default="zero_shot", choices=["zero_shot", "euclidean_affine"])
    parser.add_argument("--affine-epochs", type=int, default=15)
    parser.add_argument("--affine-lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--neg-ratio", type=int, default=1)
    parser.add_argument("--match-demographics", action="store_true")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = load_rows()
    embeddings = {k: v.float() for k, v in torch.load(
        os.path.join(CACHE_DIR, f"embeddings_{args.frontend}.pt")).items()}
    T.EMB_DIM = next(iter(embeddings.values())).shape[0]
    gender_enc, lang_enc = build_label_encoders(rows)

    affine_model = None
    if args.config == "euclidean_affine":
        T.set_seed(args.seed)
        train_set = PairSet(rows, embeddings, gender_enc, lang_enc, "train", seed=args.seed)
        train_pairs = train_set.parent_child_pairs(neg_ratio=args.neg_ratio, match_demographics=args.match_demographics)
        train_t = T.build_pc_tensors(train_pairs)
        affine_model = T.train_euclidean_affine(train_t, args.affine_epochs, args.affine_lr, args.seed)

    pair_set = PairSet(rows, embeddings, gender_enc, lang_enc, args.split, seed=0)
    pairs = pair_set.parent_child_pairs_with_iso(neg_ratio=args.neg_ratio, match_demographics=args.match_demographics)
    scores, labels, region, raw_iso, positive_ids = build_trials(pairs, affine_model=affine_model)

    if args.match_demographics:
        pos_all, neg_all = dedupe_positive_scores(scores, labels, positive_ids)
        overall_eer = compute_eer_weighted(pos_all, neg_all)
    else:
        overall_eer = compute_eer(scores, labels)
    print(f"[{args.frontend}] {args.split} ({args.config}): overall EER={overall_eer:.4f} (n={len(scores)} trials)\n")

    import numpy as np
    scores_a, labels_a, region_a = np.asarray(scores), np.asarray(labels), np.asarray(region)
    positive_ids_a = np.asarray(positive_ids)

    region_counts = Counter(region)
    results = {
        "frontend": args.frontend, "split": args.split, "config": args.config,
        "overall_eer": overall_eer, "n_trials": len(scores),
        "regions": {},
    }
    print(f"{'Region':<32}{'n_trials':>10}{'n_pos':>8}{'n_neg':>8}{'EER':>10}{'95% CI':>20}")
    for reg in sorted(region_counts, key=lambda r: -region_counts[r]):
        mask = region_a == reg
        eer, lo, hi, n_pos, n_neg = safe_eer(scores_a[mask], labels_a[mask], positive_ids_a[mask])
        results["regions"][reg] = {
            "n_trials": int(mask.sum()), "n_pos": n_pos, "n_neg": n_neg,
            "eer": eer, "ci": [lo, hi],
        }
        if eer == eer:
            eer_str, ci_str = f"{eer:.4f}", f"[{lo:.3f}, {hi:.3f}]"
        else:
            eer_str, ci_str = "NaN", "n/a (too few trials)"
        print(f"{reg:<32}{int(mask.sum()):>10}{n_pos:>8}{n_neg:>8}{eer_str:>10}  {ci_str:>20}")

    unmapped_iso = sorted({iso for iso, r in zip(raw_iso, region) if r == REGION_UNKNOWN and iso})
    if unmapped_iso:
        print(f"\n{len(unmapped_iso)} distinct country-ISO value(s) fell into "
              f"'{REGION_UNKNOWN}' (not in country_regions.py's table, or a "
              f"canonicalize_metadata.py 'UNK:' placeholder) -- not folded "
              f"into any real region: {unmapped_iso}")
    results["unmapped_iso_values"] = unmapped_iso

    valid_eers = [v["eer"] for v in results["regions"].values() if v["eer"] == v["eer"]]
    if valid_eers:
        spread = max(valid_eers) - min(valid_eers)
        print(f"\nSpread across well-powered regions (n>={MIN_PER_CLASS} per class): "
              f"{min(valid_eers):.4f} - {max(valid_eers):.4f} (range {spread:.4f}), "
              f"vs. pooled overall EER {overall_eer:.4f}.")
        results["well_powered_region_eer_range"] = [min(valid_eers), max(valid_eers)]

    suffix = "" if args.config == "zero_shot" else f"_{args.config}"
    suffix += "_matched" if args.match_demographics else ""
    out_path = os.path.join(RESULTS_DIR, f"region_fairness_{args.frontend}_{args.split}{suffix}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
