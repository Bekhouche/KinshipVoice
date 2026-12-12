"""
Bootstrap that resamples whole families instead of trials, to check that the
correlation between trials does not make the confidence intervals too narrow.

Usage:
    python src/family_bootstrap.py [--neg-ratio] [--match-demographics] [--grl-lambda] [--recon-weight]
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

import train as T
from evaluate import (bootstrap_eer_ci_weighted, cluster_bootstrap_eer_ci_weighted,
                       compute_eer_weighted, dedupe_positive_scores)
from pairs_dataset import PairSet, build_label_encoders, load_rows

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def zero_shot_scores(pairs):
    parent_emb = torch.stack([p["parent_emb"] for p in pairs])
    child_emb = torch.stack([p["child_emb"] for p in pairs])
    neg_child_emb = torch.stack([p["neg_child_emb"] for p in pairs])
    pos = F.cosine_similarity(parent_emb, child_emb, dim=-1).numpy()
    neg = F.cosine_similarity(parent_emb, neg_child_emb, dim=-1).numpy()
    return pos, neg


def weighted_and_clustered(scores, labels, positive_ids, family_ids, neg_own_family_ids=None,
                            n_boot=2000, seed=0):
    """Trial-level and family-cluster-level bootstrap CIs, both using
    unique-positive-weighted EER (dedupe_positive_scores/compute_eer_weighted),
    consistent with every headline table (Section experiments-significance)
    -- this check previously used the naive, duplicated-positive convention,
    disclosed in the paper as inconsistent with the rest of the paper
    until migrated.

    neg_own_family_ids, if given, additionally clusters negatives by the
    *substituted child's own* family rather than the anchor's family --
    resamples by which reused identity was drawn as an impostor, rather than
    by which family the trial's positive anchor belongs to. The disclosed
    gap this closes: under match_demographics, a small pool of distinct
    children fills every negative slot (e.g. 902 slots from only 317
    distinct children), so two trials with different anchors can still be
    correlated through sharing the same substituted negative -- a source of
    correlation the anchor-family-only cluster bootstrap does not capture.
    Reporting both CIs (anchor-family-clustered and
    negative-identity-clustered) rather than only one is a practical
    stand-in for a full multiway-cluster bootstrap: if resampling by either
    dimension alone gives a similar interval, that is evidence neither
    correlation source alone is driving the result away from the trial-level
    CI."""
    pos_scores, neg_scores = dedupe_positive_scores(scores, labels, positive_ids)
    # dedupe_positive_scores keeps the first-seen score per positive_id; its
    # cluster id must come from that same first-seen row for the two to
    # stay aligned.
    seen = {}
    for pid, fam, lab in zip(positive_ids, family_ids, labels):
        if lab == 1 and pid not in seen:
            seen[pid] = fam
    pos_family_ids = np.array(list(seen.values()))
    neg_family_ids = np.array([f for f, l in zip(family_ids, labels) if l == 0])

    point = compute_eer_weighted(pos_scores, neg_scores)
    trial_point, trial_lo, trial_hi = bootstrap_eer_ci_weighted(pos_scores, neg_scores, n_boot=n_boot, seed=seed)
    clust_point, clust_lo, clust_hi = cluster_bootstrap_eer_ci_weighted(
        pos_scores, neg_scores, pos_family_ids, neg_family_ids, n_boot=n_boot, seed=seed)
    n_families = len(set(family_ids))

    neg_id_clust_lo = neg_id_clust_hi = None
    if neg_own_family_ids is not None:
        neg_own_ids = np.array([f for f, l in zip(neg_own_family_ids, labels) if l == 0])
        _, neg_id_clust_lo, neg_id_clust_hi = cluster_bootstrap_eer_ci_weighted(
            pos_scores, neg_scores, pos_family_ids, neg_own_ids, n_boot=n_boot, seed=seed)

    return point, trial_lo, trial_hi, clust_lo, clust_hi, n_families, neg_id_clust_lo, neg_id_clust_hi


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--neg-ratio", type=int, default=1)
    parser.add_argument("--match-demographics", action="store_true")
    parser.add_argument("--grl-lambda", type=float, default=1.0)
    parser.add_argument("--recon-weight", type=float, default=2.0)
    args = parser.parse_args()
    md, nr = args.match_demographics, args.neg_ratio
    tag = "family_bootstrap_matched" if md else "family_bootstrap"

    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = load_rows()
    results = {}

    for frontend in ("ecapa", "redimnet"):
        embeddings = T.load_embeddings(frontend)
        T.EMB_DIM = next(iter(embeddings.values())).shape[0]
        gender_enc, lang_enc = build_label_encoders(rows)

        test_set = PairSet(rows, embeddings, gender_enc, lang_enc, "test", seed=0)
        test_pc = test_set.parent_child_pairs(neg_ratio=nr, match_demographics=md)

        pos, neg = zero_shot_scores(test_pc)
        scores = pos.tolist() + neg.tolist()
        labels = [1] * len(pos) + [0] * len(neg)
        positive_ids = [p["positive_id"] for p in test_pc] * 2
        family_ids = [p["family_id"] for p in test_pc] * 2
        neg_own_family_ids = [p["neg_family_id"] for p in test_pc] * 2

        (trial_point, trial_lo, trial_hi, clust_lo, clust_hi, n_families,
         negid_lo, negid_hi) = weighted_and_clustered(
            scores, labels, positive_ids, family_ids,
            neg_own_family_ids=neg_own_family_ids, n_boot=2000, seed=0)

        print(f"[zero-shot cosine, {frontend}] EER={trial_point:.4f} | "
              f"trial-level CI [{trial_lo:.4f}, {trial_hi:.4f}] (width {trial_hi-trial_lo:.4f}) | "
              f"family-cluster CI [{clust_lo:.4f}, {clust_hi:.4f}] (width {clust_hi-clust_lo:.4f}) | "
              f"negative-identity-cluster CI [{negid_lo:.4f}, {negid_hi:.4f}] (width {negid_hi-negid_lo:.4f}), "
              f"{n_families} distinct families")

        results[f"zero_shot_{frontend}"] = {
            "eer": trial_point, "n_families": n_families,
            "neg_identity_cluster_ci": [negid_lo, negid_hi],
            "trial_ci": [trial_lo, trial_hi], "cluster_ci": [clust_lo, clust_hi],
        }

    # Best exploratory system: disentangle+hyperbolic, variance+scale, ReDimNet
    # (hyperparameters passed in -- the val-selected best point differs by protocol,
    # see sweep.py/sweep_matched results).
    T.set_seed(0)
    frontend = "redimnet"
    embeddings = T.load_embeddings(frontend)
    T.EMB_DIM = next(iter(embeddings.values())).shape[0]
    gender_enc, lang_enc = build_label_encoders(rows)

    train_set = PairSet(rows, embeddings, gender_enc, lang_enc, "train", seed=0)
    test_set = PairSet(rows, embeddings, gender_enc, lang_enc, "test", seed=0)
    train_pc = train_set.parent_child_pairs(neg_ratio=nr, match_demographics=md)
    test_pc = test_set.parent_child_pairs(neg_ratio=nr, match_demographics=md)
    train_t = T.build_pc_tensors(train_pc)
    test_t = T.build_pc_tensors(test_pc)

    disentangler = T.train_disentangler(
        train_t, len(gender_enc), len(lang_enc), 40, 1e-3, args.grl_lambda, 0,
        recon_weight=args.recon_weight, anti_collapse="variance")
    disentangler.eval()

    def residual_fn(x):
        return disentangler(x)["e_res"]

    hyp_model = T.train_hyperbolic(train_t, residual_fn, 15, 1e-3, 0)
    hyp_model.eval()

    test_scores, test_labels = T.score_pc("full", test_t, disentangler, hyp_model, None)
    positive_ids = [p["positive_id"] for p in test_pc] * 2
    family_ids = [p["family_id"] for p in test_pc] * 2
    neg_own_family_ids = [p["neg_family_id"] for p in test_pc] * 2

    (trial_point, trial_lo, trial_hi, clust_lo, clust_hi, n_families,
     negid_lo, negid_hi) = weighted_and_clustered(
        test_scores, test_labels, positive_ids, family_ids,
        neg_own_family_ids=neg_own_family_ids, n_boot=2000, seed=0)
    print(f"[ours, variance+scale, redimnet] EER={trial_point:.4f} | "
          f"trial-level CI [{trial_lo:.4f}, {trial_hi:.4f}] (width {trial_hi-trial_lo:.4f}) | "
          f"family-cluster CI [{clust_lo:.4f}, {clust_hi:.4f}] (width {clust_hi-clust_lo:.4f}) | "
          f"negative-identity-cluster CI [{negid_lo:.4f}, {negid_hi:.4f}] (width {negid_hi-negid_lo:.4f}), "
          f"{n_families} distinct families")
    results["ours_variance_redimnet"] = {
        "eer": trial_point, "n_families": n_families,
        "trial_ci": [trial_lo, trial_hi], "cluster_ci": [clust_lo, clust_hi],
        "neg_identity_cluster_ci": [negid_lo, negid_hi],
    }

    out_path = os.path.join(RESULTS_DIR, f"{tag}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
