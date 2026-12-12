"""
Mutual information (bits) between the kinship label and gender match, country and
language match, and the zero-shot score, conditioned on relation type.

Usage:
    python src/mutual_information_analysis.py
"""
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import mutual_info_score

from pairs_dataset import PARENT_CHILD_TYPES, PairSet, build_label_encoders, load_rows

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")


def bits(x, y):
    """mutual_info_score returns nats; convert to bits."""
    return mutual_info_score(x, y) / np.log(2)


def build_all_trials(rows, embeddings, gender_enc, lang_enc):
    """Pools parent-child trials across all three splits."""
    all_pairs = []
    for split in ("train", "val", "test"):
        pair_set = PairSet(rows, embeddings, gender_enc, lang_enc, split, seed=0)
        all_pairs.extend(pair_set.parent_child_pairs(neg_ratio=1))
    return all_pairs


def main():
    rows = load_rows()
    embeddings = {k: v.float() for k, v in torch.load(
        os.path.join(CACHE_DIR, "embeddings_redimnet.pt")).items()}
    gender_enc, lang_enc = build_label_encoders(rows)

    pairs = build_all_trials(rows, embeddings, gender_enc, lang_enc)
    print(f"{len(pairs)} pooled parent-child anchor rows (train+val+test) -> {2*len(pairs)} trials")

    parent_emb = torch.stack([p["parent_emb"] for p in pairs])
    child_emb = torch.stack([p["child_emb"] for p in pairs])
    neg_child_emb = torch.stack([p["neg_child_emb"] for p in pairs])
    pos_score = F.cosine_similarity(parent_emb, child_emb, dim=-1).numpy()
    neg_score = F.cosine_similarity(parent_emb, neg_child_emb, dim=-1).numpy()
    score = np.concatenate([pos_score, neg_score])

    kin = np.concatenate([np.ones(len(pairs)), np.zeros(len(pairs))]).astype(int)
    pair_type = np.array([p["pair_type"] for p in pairs] * 2)
    gender_match = np.ones(len(kin), dtype=int)  # constant within relation type by construction; see docstring
    country_match = np.concatenate([
        np.array([p["parent_country"] == p["child_country"] for p in pairs]),
        np.array([p["parent_country"] == p["neg_child_country"] for p in pairs]),
    ]).astype(int)
    lang_match = np.concatenate([
        np.array([p["parent_language"] == p["child_language"] for p in pairs]),
        np.array([p["parent_language"] == p["neg_child_language"] for p in pairs]),
    ]).astype(int)
    country_lang_match = (country_match & lang_match).astype(int)

    # 10-bin discretization of the continuous score, fixed edges shared
    # across relation types so bin counts are comparable.
    score_bins = np.quantile(score, np.linspace(0, 1, 11))
    score_bins[0] -= 1e-6
    score_bins[-1] += 1e-6
    score_disc = np.digitize(score, score_bins) - 1

    results = {"per_relation": {}, "conditional_mi_bits": {}}
    predictors = {
        "gender_match": gender_match,
        "country_match": country_match,
        "language_match": lang_match,
        "country_and_language_match": country_lang_match,
        "zero_shot_cosine_score_10bin": score_disc,
    }

    n_total = len(kin)
    knn_name = "zero_shot_cosine_score_knn"
    weighted_mi = {name: 0.0 for name in predictors}
    weighted_mi[knn_name] = 0.0
    for rel in sorted(PARENT_CHILD_TYPES):
        mask = pair_type == rel
        n_rel = int(mask.sum())
        if n_rel < 20:
            continue
        weight = n_rel / n_total
        rel_result = {"n_trials": n_rel}
        for name, values in predictors.items():
            mi = bits(values[mask], kin[mask])
            rel_result[f"mi_{name}_bits"] = mi
            weighted_mi[name] += weight * mi
        # KNN-based estimator (Ross 2014) on the raw continuous score, no
        # binning -- the robustness check for the histogram estimate above.
        knn_mi = mutual_info_classif(
            score[mask].reshape(-1, 1), kin[mask],
            discrete_features=False, n_neighbors=3, random_state=0,
        )[0] / np.log(2)
        rel_result[f"mi_{knn_name}_bits"] = float(knn_mi)
        weighted_mi[knn_name] += weight * knn_mi
        results["per_relation"][rel] = rel_result
        print(f"[{rel}] n={n_rel} | " + " | ".join(
            f"{name}={rel_result[f'mi_{name}_bits']:.4f}b" for name in predictors)
            + f" | {knn_name}={knn_mi:.4f}b")

    results["conditional_mi_bits"] = weighted_mi
    print("\nSample-size-weighted conditional MI (bits), averaged across the four relation types:")
    for name, mi in weighted_mi.items():
        print(f"  I({name} ; kin | relation_type) = {mi:.4f} bits")

    # Unconditional (pooled, NOT controlling for relation type) MI for gender match,
    # to show explicitly how much of its raw correlation is purely definitional.
    unconditional_gender_mi = bits(gender_match, kin)
    print(f"\nFor reference, unconditional I(gender_match; kin) = {unconditional_gender_mi:.4f} bits "
          f"(meaningless here since gender_match is a constant column -- see docstring).")

    out_path = os.path.join(RESULTS_DIR, "mutual_information_analysis.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
