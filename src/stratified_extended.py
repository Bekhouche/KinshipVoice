"""
Extended stratified analysis of the legacy trials, including trained systems.

Usage:
    python src/stratified_extended.py
"""
import json
import os

import numpy as np
import torch
import torch.optim as optim

import train as T
from evaluate import bootstrap_eer_ci, compute_eer
from pairs_dataset import PairSet, build_label_encoders, load_rows
from sota_tripletnet import TripletNetSOTA, TripletLossSOTA, train_epoch_sota, standardize

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def country_lang_match(pairs):
    pos_match = np.array([p["parent_country"] == p["child_country"] and
                           p["parent_language"] == p["child_language"] for p in pairs])
    neg_match = np.array([p["parent_country"] == p["neg_child_country"] and
                           p["parent_language"] == p["neg_child_language"] for p in pairs])
    return np.concatenate([pos_match, neg_match])


def safe_eer_ci(scores, labels, min_per_class=15):
    n_pos, n_neg = int((labels == 1).sum()), int((labels == 0).sum())
    if n_pos < min_per_class or n_neg < min_per_class:
        return float("nan"), float("nan"), float("nan"), n_pos, n_neg
    point, lo, hi = bootstrap_eer_ci(scores, labels, n_boot=2000, seed=0)
    return point, lo, hi, n_pos, n_neg


def report(name, scores, labels, same_mask):
    scores, labels = np.asarray(scores), np.asarray(labels)
    overall = compute_eer(scores, labels)
    same_p, same_lo, same_hi, same_pos, same_neg = safe_eer_ci(scores[same_mask], labels[same_mask])
    diff_p, diff_lo, diff_hi, diff_pos, diff_neg = safe_eer_ci(scores[~same_mask], labels[~same_mask])
    print(f"[{name}] overall={overall:.4f} | same-country+lang={same_p:.4f} "
          f"[{same_lo:.4f},{same_hi:.4f}] (n_pos={same_pos},n_neg={same_neg}) | "
          f"different={diff_p:.4f} [{diff_lo:.4f},{diff_hi:.4f}] (n_pos={diff_pos},n_neg={diff_neg})")
    return {
        "overall_eer": overall,
        "same_country_language_eer": same_p, "same_country_language_ci": [same_lo, same_hi],
        "same_country_language_n_pos": same_pos, "same_country_language_n_neg": same_neg,
        "different_eer": diff_p, "different_ci": [diff_lo, diff_hi],
        "different_n_pos": diff_pos, "different_n_neg": diff_neg,
    }


def main():
    rows = load_rows()
    results = {}

    # --- Sun et al. SOTA TripletNet, ECAPA + ReDimNet ---
    for frontend in ("ecapa", "redimnet"):
        T.set_seed(0)
        embeddings = T.load_embeddings(frontend)
        dim = next(iter(embeddings.values())).shape[0]
        gender_enc, lang_enc = build_label_encoders(rows)

        train_set = PairSet(rows, embeddings, gender_enc, lang_enc, "train", seed=0)
        test_set = PairSet(rows, embeddings, gender_enc, lang_enc, "test", seed=0)
        train_pc = train_set.parent_child_pairs(neg_ratio=1)
        test_pc = test_set.parent_child_pairs(neg_ratio=1)
        train_t = T.build_pc_tensors(train_pc)
        test_t = T.build_pc_tensors(test_pc)

        train_anchor, test_anchor = standardize(train_t["parent_emb"], test_t["parent_emb"])
        train_pos, test_pos = standardize(train_t["child_emb"], test_t["child_emb"])
        train_neg, test_neg = standardize(train_t["neg_child_emb"], test_t["neg_child_emb"])

        model = TripletNetSOTA(input_dim=dim)
        criterion = TripletLossSOTA()
        optimizer = optim.SGD(model.parameters(), lr=1e-3, momentum=0.9)
        for _ in range(5):
            train_epoch_sota(model, criterion, optimizer, train_anchor, train_pos, train_neg)

        model.eval()
        with torch.no_grad():
            a_out, p_out, n_out = model(test_anchor), model(test_pos), model(test_neg)
            pos_score = -torch.nn.functional.pairwise_distance(a_out, p_out)
            neg_score = -torch.nn.functional.pairwise_distance(a_out, n_out)
        scores = torch.cat([pos_score, neg_score]).numpy()
        labels = np.concatenate([np.ones(len(pos_score)), np.zeros(len(neg_score))])
        same_mask = country_lang_match(test_pc)

        results[f"sota_tripletnet_{frontend}"] = report(f"Sun et al., {frontend}", scores, labels, same_mask)

    # --- Ours: disentangle + hyperbolic, variance+scale, ReDimNet (best exploratory) ---
    T.set_seed(0)
    embeddings = T.load_embeddings("redimnet")
    T.EMB_DIM = next(iter(embeddings.values())).shape[0]
    gender_enc, lang_enc = build_label_encoders(rows)

    train_set = PairSet(rows, embeddings, gender_enc, lang_enc, "train", seed=0)
    test_set = PairSet(rows, embeddings, gender_enc, lang_enc, "test", seed=0)
    train_pc = train_set.parent_child_pairs(neg_ratio=1)
    test_pc = test_set.parent_child_pairs(neg_ratio=1)
    train_t = T.build_pc_tensors(train_pc)
    test_t = T.build_pc_tensors(test_pc)

    disentangler = T.train_disentangler(
        train_t, len(gender_enc), len(lang_enc), 40, 1e-3, 0.5, 0,
        recon_weight=0.5, anti_collapse="variance")
    disentangler.eval()

    def residual_fn(x):
        return disentangler(x)["e_res"]

    hyp_model = T.train_hyperbolic(train_t, residual_fn, 15, 1e-3, 0)
    hyp_model.eval()

    test_scores, test_labels = T.score_pc("full", test_t, disentangler, hyp_model, None)
    same_mask = country_lang_match(test_pc)
    results["ours_variance_redimnet"] = report("Ours, variance+scale, ReDimNet", test_scores, test_labels, same_mask)

    out_path = os.path.join(RESULTS_DIR, "stratified_extended.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
