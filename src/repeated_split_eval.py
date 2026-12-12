"""
Compares the released split with independently drawn family-disjoint splits.

Usage:
    python src/repeated_split_eval.py [--frontend] [--n-folds] [--train-frac] [--include-affine] [--affine-epochs] [--affine-lr] [--neg-ratio] [--match-demographics]
"""
import argparse
import json
import os
import random

import numpy as np
import torch

import train as T
from evaluate import (bootstrap_eer_ci, bootstrap_eer_ci_weighted, compute_eer,
                       compute_eer_weighted, dedupe_positive_scores)
from pairs_dataset import PairSet, build_label_encoders, load_rows

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
SEED_OFFSET = 1000  # keeps these folds' RNG streams well clear of seed=0, the official split's seed


def resplit_families(rows, seed, train_frac=0.85):
    """Random family-disjoint train/test partition -- no relation-type
    stratification (unlike the shipped split's greedy deficit-minimization
    heuristic, the paper Section dataset-stats): this script cares about
    resampling variance in the pooled EER, not about reproducing the
    shipped split's exact per-relation-type quotas."""
    fam_ids = sorted(set(r["family_id"] for r in rows))
    rng = random.Random(seed)
    rng.shuffle(fam_ids)
    n_train = int(len(fam_ids) * train_frac)
    train_fams = set(fam_ids[:n_train])
    new_rows = []
    for r in rows:
        nr = dict(r)
        nr["split"] = "rs_train" if r["family_id"] in train_fams else "rs_test"
        new_rows.append(nr)
    return new_rows


def build_trials_with_meta(pairs):
    """Zero-shot cosine scores plus trial-aligned same-country/language flag
    and positive_id, mirroring stratified_analysis.py's build_trials exactly
    (same [pos; neg] concatenation convention) so results are directly
    comparable. positive_id lets callers dedupe a positive's row when
    match_demographics's up-to-neg_ratio-per-positive sampling has
    duplicated it once per sampled negative (the same fix compute_eer_weighted
    already applies to every headline table) -- a no-op at neg_ratio=1."""
    import torch.nn.functional as F
    parent_emb = torch.stack([p["parent_emb"] for p in pairs])
    child_emb = torch.stack([p["child_emb"] for p in pairs])
    neg_child_emb = torch.stack([p["neg_child_emb"] for p in pairs])

    pos_scores = F.cosine_similarity(parent_emb, child_emb, dim=-1).numpy()
    neg_scores = F.cosine_similarity(parent_emb, neg_child_emb, dim=-1).numpy()
    scores = np.concatenate([pos_scores, neg_scores])
    labels = np.concatenate([np.ones(len(pairs)), np.zeros(len(pairs))])

    pos_same = np.array([p["parent_country"] == p["child_country"] and
                          p["parent_language"] == p["child_language"] for p in pairs])
    neg_same = np.array([p["parent_country"] == p["neg_child_country"] and
                          p["parent_language"] == p["neg_child_language"] for p in pairs])
    same = np.concatenate([pos_same, neg_same])
    positive_ids = np.array([p["positive_id"] for p in pairs] * 2)
    return scores, labels, same, positive_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frontend", default="ecapa", choices=["ecapa", "wavlm", "redimnet"])
    parser.add_argument("--n-folds", type=int, default=30)
    parser.add_argument("--train-frac", type=float, default=0.85)
    parser.add_argument("--include-affine", action="store_true",
                         help="Also train+score the Euclidean asymmetric affine baseline per fold "
                              "(cheap -- 0.3s/fold per README.md -- but not free, so opt-in)")
    parser.add_argument("--affine-epochs", type=int, default=15)
    parser.add_argument("--affine-lr", type=float, default=1e-3)
    parser.add_argument("--neg-ratio", type=int, default=1)
    parser.add_argument("--match-demographics", action="store_true")
    args = parser.parse_args()
    tag = "_matched" if args.match_demographics else ""

    os.makedirs(RESULTS_DIR, exist_ok=True)
    print(f"Loading '{args.frontend}' embeddings...")
    embeddings = T.load_embeddings(args.frontend)
    T.EMB_DIM = next(iter(embeddings.values())).shape[0]

    rows = load_rows()
    gender_enc, lang_enc = build_label_encoders(rows)

    zero_shot_eers = []
    affine_eers = []
    pooled_same_pos, pooled_same_neg = [], []
    pooled_diff_pos, pooled_diff_neg = [], []
    per_fold = []

    for i in range(args.n_folds):
        seed = SEED_OFFSET + i
        new_rows = resplit_families(rows, seed, args.train_frac)
        train_set = PairSet(new_rows, embeddings, gender_enc, lang_enc, "rs_train", seed=seed)
        test_set = PairSet(new_rows, embeddings, gender_enc, lang_enc, "rs_test", seed=seed)

        test_pairs = test_set.parent_child_pairs(neg_ratio=args.neg_ratio, match_demographics=args.match_demographics)
        if len(test_pairs) < 20:
            print(f"fold {i}: only {len(test_pairs)} test pairs, skipping.")
            continue

        scores, labels, same, positive_ids = build_trials_with_meta(test_pairs)
        pos_fold, neg_fold = dedupe_positive_scores(scores, labels, positive_ids)
        fold_eer = compute_eer_weighted(pos_fold, neg_fold)
        zero_shot_eers.append(fold_eer)

        # Dedupe WITHIN this fold before pooling across folds -- a positive
        # with >1 sampled negative under match_demographics would otherwise
        # be double/triple-counted within this fold's same/diff bucket
        # (its own same-country/language status is invariant across its
        # duplicated rows). This is separate from, and must not be confused
        # with, a physical pair legitimately reappearing across *different*
        # folds' test sets -- that cross-fold multiplicity is the pooling's
        # own intended effect (disclosed in the module docstring), not a bug
        # to remove here.
        same_pos, same_neg = dedupe_positive_scores(scores[same], labels[same], positive_ids[same])
        diff_pos, diff_neg = dedupe_positive_scores(scores[~same], labels[~same], positive_ids[~same])
        pooled_same_pos.append(same_pos); pooled_same_neg.append(same_neg)
        pooled_diff_pos.append(diff_pos); pooled_diff_neg.append(diff_neg)

        fold_record = {"seed": seed, "n_test_pairs": len(test_pairs), "zero_shot_eer": fold_eer}

        if args.include_affine:
            train_pairs = train_set.parent_child_pairs(neg_ratio=args.neg_ratio, match_demographics=args.match_demographics)
            train_t = T.build_pc_tensors(train_pairs)
            test_t = T.build_pc_tensors(test_pairs)
            T.set_seed(seed)
            affine_model = T.train_euclidean_affine(train_t, args.affine_epochs, args.affine_lr, seed)
            affine_scores, affine_labels = T.score_pc("euclidean_affine", test_t, affine_model=affine_model)
            pos_aff, neg_aff = dedupe_positive_scores(affine_scores, affine_labels, positive_ids)
            affine_eer = compute_eer_weighted(pos_aff, neg_aff)
            affine_eers.append(affine_eer)
            fold_record["euclidean_affine_eer"] = affine_eer

        per_fold.append(fold_record)
        print(f"fold {i} (seed={seed}): n_test_pairs={len(test_pairs)} zero_shot_eer={fold_eer:.4f}"
              + (f" affine_eer={fold_record.get('euclidean_affine_eer', float('nan')):.4f}" if args.include_affine else ""))

    zero_shot_eers = np.array(zero_shot_eers)
    print(f"\nZero-shot cosine EER across {len(zero_shot_eers)} independently redrawn "
          f"family-disjoint partitions ({args.frontend}):")
    print(f"  mean={zero_shot_eers.mean():.4f}  std={zero_shot_eers.std():.4f}  "
          f"min={zero_shot_eers.min():.4f}  max={zero_shot_eers.max():.4f}")

    official_eer = None
    official_path = os.path.join(RESULTS_DIR, f"zero_shot_cosine{tag}_{args.frontend}.json")
    baselines_path = os.path.join(RESULTS_DIR, f"frontend_baselines{tag}.json")
    if os.path.exists(official_path):
        official_eer = json.load(open(official_path)).get("test_pc_eer")
    elif os.path.exists(baselines_path):
        official_eer = json.load(open(baselines_path)).get(args.frontend, {}).get("test_eer")
    if official_eer is not None:
        z = (official_eer - zero_shot_eers.mean()) / max(zero_shot_eers.std(), 1e-9)
        in_range = zero_shot_eers.min() <= official_eer <= zero_shot_eers.max()
        print(f"  Official shipped-split test EER: {official_eer:.4f} "
              f"({z:+.2f} std from the resampled mean -- within the resampled range: {in_range})")
    else:
        print("  (No official-split baseline result file found to compare against -- "
              "run baseline_eval.py or train.py --config zero_shot_cosine first.)")

    results = {
        "frontend": args.frontend, "n_folds": len(zero_shot_eers), "train_frac": args.train_frac,
        "zero_shot_eer_per_fold": zero_shot_eers.tolist(),
        "zero_shot_eer_mean": float(zero_shot_eers.mean()), "zero_shot_eer_std": float(zero_shot_eers.std()),
        "zero_shot_eer_min": float(zero_shot_eers.min()), "zero_shot_eer_max": float(zero_shot_eers.max()),
        "official_split_test_eer": official_eer,
        "per_fold": per_fold,
    }

    if args.include_affine and affine_eers:
        affine_eers = np.array(affine_eers)
        print(f"\nEuclidean affine EER across {len(affine_eers)} folds: mean={affine_eers.mean():.4f} "
              f"std={affine_eers.std():.4f} min={affine_eers.min():.4f} max={affine_eers.max():.4f}")
        results["affine_eer_mean"] = float(affine_eers.mean())
        results["affine_eer_std"] = float(affine_eers.std())

    # Pooled same-country/language subset, across all folds -- far larger n than
    # the official split's 17 negative trials, at the cost of cross-fold
    # correlation from families/pairs appearing in more than one fold's test set
    # (disclosed above and in the module docstring, not hidden). Each fold's
    # own within-fold duplicated-positive issue is already resolved before
    # this point (see the dedupe_positive_scores calls above); concatenating
    # deduped pos/neg arrays across folds does not need a second dedup pass.
    same_pos = np.concatenate(pooled_same_pos) if pooled_same_pos else np.array([])
    same_neg = np.concatenate(pooled_same_neg) if pooled_same_neg else np.array([])
    diff_pos = np.concatenate(pooled_diff_pos) if pooled_diff_pos else np.array([])
    diff_neg = np.concatenate(pooled_diff_neg) if pooled_diff_neg else np.array([])

    n_same_pos, n_same_neg = len(same_pos), len(same_neg)
    print(f"\nPooled same-country-and-language subset across all folds: "
          f"{n_same_pos} positive, {n_same_neg} negative trials "
          f"(vs. 17 negatives in the single official test split).")
    if n_same_pos >= 15 and n_same_neg >= 15:
        same_eer, same_lo, same_hi = bootstrap_eer_ci_weighted(same_pos, same_neg, n_boot=2000, seed=0)
        print(f"  Pooled same-country-and-language EER: {same_eer:.4f} [{same_lo:.4f}, {same_hi:.4f}]")
        results["pooled_same_country_language"] = {
            "eer": same_eer, "ci": [same_lo, same_hi], "n_pos": n_same_pos, "n_neg": n_same_neg,
        }
    diff_eer, diff_lo, diff_hi = bootstrap_eer_ci_weighted(diff_pos, diff_neg, n_boot=2000, seed=0)
    print(f"  Pooled different-country-or-language EER: {diff_eer:.4f} [{diff_lo:.4f}, {diff_hi:.4f}] "
          f"(n_pos={len(diff_pos)}, n_neg={len(diff_neg)})")
    results["pooled_different"] = {
        "eer": diff_eer, "ci": [diff_lo, diff_hi],
        "n_pos": len(diff_pos), "n_neg": len(diff_neg),
    }

    out_path = os.path.join(RESULTS_DIR, f"repeated_split_eval_{args.frontend}{tag}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
