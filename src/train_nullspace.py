"""
Null-space projection (Stage 1 without an adversary) followed by hyperbolic scoring.

Usage:
    python src/train_nullspace.py [--frontend] [--iterations] [--hyp-epochs] [--lr] [--neg-ratio] [--match-demographics] [--seed]
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

import train as T
from evaluate import compute_eer, compute_eer_weighted, dedupe_positive_scores, demographic_probe_accuracy, save_trials
from nullspace import apply_projection, fit_nullspace_projector
from pairs_dataset import PairSet, build_label_encoders, load_rows

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frontend", required=True, choices=["ecapa", "wavlm", "redimnet"])
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument("--hyp-epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--neg-ratio", type=int, default=1)
    parser.add_argument("--match-demographics", action="store_true",
                         help="Primary protocol: negatives must also match the positive's "
                              "parent country/language (see train.py's identical flag).")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    T.set_seed(args.seed)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print(f"Loading '{args.frontend}' embeddings and metadata...")
    embeddings = T.load_embeddings(args.frontend)
    T.EMB_DIM = next(iter(embeddings.values())).shape[0]
    print(f"Embedding dimension: {T.EMB_DIM}")

    rows = load_rows()
    gender_enc, lang_enc = build_label_encoders(rows)

    train_set = PairSet(rows, embeddings, gender_enc, lang_enc, "train", seed=args.seed)
    val_set = PairSet(rows, embeddings, gender_enc, lang_enc, "val", seed=args.seed)
    test_set = PairSet(rows, embeddings, gender_enc, lang_enc, "test", seed=args.seed)

    train_pc = train_set.parent_child_pairs(neg_ratio=args.neg_ratio, match_demographics=args.match_demographics)
    val_pc = val_set.parent_child_pairs(neg_ratio=args.neg_ratio, match_demographics=args.match_demographics)
    test_pc = test_set.parent_child_pairs(neg_ratio=args.neg_ratio, match_demographics=args.match_demographics)
    print(f"Parent-child pairs -- train: {len(train_pc)}, val: {len(val_pc)}, test: {len(test_pc)}")

    train_t = T.build_pc_tensors(train_pc)
    val_t = T.build_pc_tensors(val_pc)
    test_t = T.build_pc_tensors(test_pc)

    # Fit the null-space projector on pooled train parent+child embeddings/genders.
    x_train = torch.cat([train_t["parent_emb"], train_t["child_emb"]], dim=0).numpy()
    gender_train = torch.cat([train_t["parent_gender"], train_t["child_gender"]], dim=0).numpy()

    print(f"Fitting INLP projector ({args.iterations} max iterations)...")
    P, log = fit_nullspace_projector(x_train, gender_train, iterations=args.iterations)
    print(f"Classifier accuracy per iteration (stops early once near-chance): "
          f"{[f'{a:.3f}' for a in log]}")
    print(f"Directions actually removed: {len(log)}")

    def residual_fn(x):
        return apply_projection(x, P)

    # Probe: can a fresh logistic-regression probe still recover gender from the projected space?
    x_train_proj = residual_fn(torch.from_numpy(x_train).float()).numpy()
    train_probe = demographic_probe_accuracy(x_train_proj, gender_train, seed=args.seed)

    x_val_proj = residual_fn(torch.cat([val_t["parent_emb"], val_t["child_emb"]], dim=0)).numpy()
    gender_val = torch.cat([val_t["parent_gender"], val_t["child_gender"]], dim=0).numpy()
    val_probe = demographic_probe_accuracy(x_val_proj, gender_val, seed=args.seed)

    x_test_proj = residual_fn(torch.cat([test_t["parent_emb"], test_t["child_emb"]], dim=0)).numpy()
    gender_test = torch.cat([test_t["parent_gender"], test_t["child_gender"]], dim=0).numpy()
    test_probe = demographic_probe_accuracy(x_test_proj, gender_test, seed=args.seed)

    print(f"Gender-probe accuracy after projection -- train: {train_probe:.4f}  "
          f"val: {val_probe:.4f}  test: {test_probe:.4f}")

    print("Training Stage 2 (hyperbolic projector) on the null-space-projected residual...")
    hyp_model = T.train_hyperbolic(train_t, residual_fn, args.hyp_epochs, args.lr, args.seed)
    hyp_model.eval()

    from hyperbolic import entailment_energy

    def score(t):
        with torch.no_grad():
            p_hyp = hyp_model(residual_fn(t["parent_emb"]))
            c_hyp = hyp_model(residual_fn(t["child_emb"]))
            n_hyp = hyp_model(residual_fn(t["neg_child_emb"]))
            pos = -entailment_energy(p_hyp, c_hyp)
            neg = -entailment_energy(p_hyp, n_hyp)
        scores = torch.cat([pos, neg]).numpy()
        labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
        return scores, labels

    tag = "full_nullspace_matched" if args.match_demographics else "full_nullspace"
    # Non-default --iterations gets its own filename (default keeps the
    # original name for backward compatibility with every already-reported
    # result) so an iteration-count sweep doesn't overwrite the same file
    # on every run (the same fix train.py's --seed applies).
    if args.iterations != 15:
        tag += f"_iter{args.iterations}"
    results = {"config": "full_nullspace", "frontend": args.frontend,
               "iterations_removed": len(log), "train_probe_acc": train_probe,
               "val_probe_acc": val_probe, "test_probe_acc": test_probe}
    try:  # round-2 patch 2026-11-28
        from probe_fixed import fixed_probes
        results["probe_fixed_raw"] = fixed_probes(test_pc, embeddings, rows, None, seed=args.seed)
        results["probe_fixed_residual"] = fixed_probes(test_pc, embeddings, rows, residual_fn, seed=args.seed)
        print("probe_fixed:", {k: {a: round(v["acc"], 3) for a, v in d.items()}
                               for k, d in results.items() if k.startswith("probe_fixed")})
    except Exception as exc:
        print("probe_fixed failed:", exc)
    if args.match_demographics:
        results["match_demographics_stats"] = {
            "val": {"excluded": val_set.last_match_excluded, "total": val_set.last_match_total},
            "test": {"excluded": test_set.last_match_excluded, "total": test_set.last_match_total},
        }

    pc_by_split = {"val": val_pc, "test": test_pc}
    for split_name, t in (("val", val_t), ("test", test_t)):
        scores, labels = score(t)
        pair_types = [p["pair_type"] for p in pc_by_split[split_name]] * 2
        positive_ids = [p["positive_id"] for p in pc_by_split[split_name]] * 2
        if args.match_demographics:
            pos_scores, neg_scores = dedupe_positive_scores(scores, labels, positive_ids)
            eer = compute_eer_weighted(pos_scores, neg_scores)
            results[f"{split_name}_pc_eer_naive_duplicated"] = compute_eer(scores, labels)
            results[f"{split_name}_pc_n_unique_positives"] = len(pos_scores)
            results[f"{split_name}_pc_n_negatives"] = len(neg_scores)
        else:
            eer = compute_eer(scores, labels)
        results[f"{split_name}_pc_eer"] = eer
        print(f"{split_name} parent-child strict-KV EER: {eer:.4f}")
        save_trials(
            os.path.join(RESULTS_DIR, "trials", f"{tag}_{args.frontend}_{split_name}_pc.csv"),
            scores, labels, pair_types=pair_types, extra={"positive_id": positive_ids},
        )

    out_path = os.path.join(RESULTS_DIR, f"{tag}_{args.frontend}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote results to {out_path}")


if __name__ == "__main__":
    main()
