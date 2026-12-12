"""
Grid sweep over the adversarial weight (lambda) and the anti-collapse weight (gamma)
for one front end and one anti-collapse variant.

Usage:
    python src/sweep.py [--frontend] [--anti-collapse] [--neg-ratio] [--match-demographics]
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
import torch

from evaluate import compute_eer, compute_eer_weighted, dedupe_positive_scores, demographic_probe_accuracy
from pairs_dataset import PairSet, build_label_encoders, load_rows
import train as T

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

GRL_LAMBDAS = [0.5, 1.0, 2.0]
RECON_WEIGHTS = [0.5, 1.0, 2.0]
LR = 1e-3
DISENTANGLE_EPOCHS = 40
HYPERBOLIC_EPOCHS = 15
SEED = 0


def probe_on(disentangler, t):
    with torch.no_grad():
        e_res = torch.cat([
            disentangler(t["parent_emb"])["e_res"], disentangler(t["child_emb"])["e_res"],
        ]).numpy()
    gender = torch.cat([t["parent_gender"], t["child_gender"]]).numpy()
    return demographic_probe_accuracy(e_res, gender, seed=SEED)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frontend", required=True, choices=["ecapa", "wavlm", "redimnet"])
    parser.add_argument("--anti-collapse", default="reconstruction", choices=["reconstruction", "variance"])
    parser.add_argument("--neg-ratio", type=int, default=1)
    parser.add_argument("--match-demographics", action="store_true",
                         help="Primary protocol: negatives must also match the positive's "
                              "parent country/language (see train.py's identical flag).")
    args = parser.parse_args()

    T.set_seed(SEED)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print(f"Loading '{args.frontend}' embeddings and metadata...")
    embeddings = T.load_embeddings(args.frontend)
    T.EMB_DIM = next(iter(embeddings.values())).shape[0]
    print(f"Embedding dimension: {T.EMB_DIM}")

    rows = load_rows()
    gender_enc, lang_enc = build_label_encoders(rows)

    train_set = PairSet(rows, embeddings, gender_enc, lang_enc, "train", seed=SEED)
    val_set = PairSet(rows, embeddings, gender_enc, lang_enc, "val", seed=SEED)
    test_set = PairSet(rows, embeddings, gender_enc, lang_enc, "test", seed=SEED)

    train_pc = train_set.parent_child_pairs(neg_ratio=args.neg_ratio, match_demographics=args.match_demographics)
    val_pc = val_set.parent_child_pairs(neg_ratio=args.neg_ratio, match_demographics=args.match_demographics)
    test_pc = test_set.parent_child_pairs(neg_ratio=args.neg_ratio, match_demographics=args.match_demographics)
    print(f"Parent-child pairs -- train: {len(train_pc)}, val: {len(val_pc)}, test: {len(test_pc)}")

    train_t = T.build_pc_tensors(train_pc)
    val_t = T.build_pc_tensors(val_pc)
    test_t = T.build_pc_tensors(test_pc)

    grid = list(itertools.product(GRL_LAMBDAS, RECON_WEIGHTS))
    results = []

    for i, (grl_lambda, recon_weight) in enumerate(grid):
        t0 = time.time()
        print(f"\n[{i+1}/{len(grid)}] grl_lambda={grl_lambda} recon_weight={recon_weight}")

        # Re-seed before every grid point: otherwise only the first point gets
        # a controlled random init and every later point's model weights are
        # contaminated by leftover global RNG state from prior points'
        # training, confounding the hyperparameter being tested with an
        # uncontrolled initialization (found 2026-07-23 -- results before this
        # fix are not directly comparable across grid points except point 1).
        T.set_seed(SEED)

        disentangler = T.train_disentangler(
            train_t, len(gender_enc), len(lang_enc), DISENTANGLE_EPOCHS, LR, grl_lambda, SEED,
            recon_weight=recon_weight, anti_collapse=args.anti_collapse,
        )
        disentangler.eval()

        val_probe = probe_on(disentangler, val_t)
        test_probe = probe_on(disentangler, test_t)

        def residual_fn(x):
            return disentangler(x)["e_res"]

        hyp_model = T.train_hyperbolic(train_t, residual_fn, HYPERBOLIC_EPOCHS, LR, SEED)
        hyp_model.eval()

        val_scores, val_labels = T.score_pc("full", val_t, disentangler, hyp_model, None)
        test_scores, test_labels = T.score_pc("full", test_t, disentangler, hyp_model, None)
        if args.match_demographics:
            val_pids = [p["positive_id"] for p in val_pc] * 2
            test_pids = [p["positive_id"] for p in test_pc] * 2
            val_pos, val_neg = dedupe_positive_scores(val_scores, val_labels, val_pids)
            test_pos, test_neg = dedupe_positive_scores(test_scores, test_labels, test_pids)
            val_eer = compute_eer_weighted(val_pos, val_neg)
            test_eer = compute_eer_weighted(test_pos, test_neg)
        else:
            val_eer = compute_eer(val_scores, val_labels)
            test_eer = compute_eer(test_scores, test_labels)

        elapsed = time.time() - t0
        from probe_fixed import fixed_probes  # round-2 patch 2026-11-28
        _fx = fixed_probes(test_pc, embeddings, rows, lambda x: disentangler(x)["e_res"], seed=SEED)
        row = {
            "grl_lambda": grl_lambda, "recon_weight": recon_weight,
            "fixed_gender_probe": _fx["gender"]["acc"], "fixed_language_probe": _fx["language"]["acc"],
            "val_probe_acc": val_probe, "test_probe_acc": test_probe,
            "val_eer": val_eer, "test_eer": test_eer, "seconds": elapsed,
        }
        results.append(row)
        print(f"  -> val_probe={val_probe:.4f} test_probe={test_probe:.4f} "
              f"val_eer={val_eer:.4f} test_eer={test_eer:.4f}  ({elapsed:.1f}s)")

        sweep_tag = f"sweep_{args.frontend}_{args.anti_collapse}" + ("_matched" if args.match_demographics else "")
        out_path = os.path.join(RESULTS_DIR, f"{sweep_tag}.json")
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    print(f"\nWrote {len(results)} sweep results to {out_path}")

    # Selected by VAL EER/probe, not test -- picking by test metric would be
    # test-set leakage (the grid point is chosen using the same data the
    # paper then reports as "the" result). Test EER at the val-selected
    # point is reported for reference only, never used to pick the point.
    best_eer = min(results, key=lambda r: r["val_eer"])
    best_probe = min(results, key=lambda r: r["val_probe_acc"])
    print(f"Best val EER:    {best_eer['val_eer']:.4f} (test EER at this point: {best_eer['test_eer']:.4f}) "
          f"at grl_lambda={best_eer['grl_lambda']}, recon_weight={best_eer['recon_weight']}")
    print(f"Lowest val leakage: {best_probe['val_probe_acc']:.4f} (test probe at this point: "
          f"{best_probe['test_probe_acc']:.4f}) at grl_lambda={best_probe['grl_lambda']}, "
          f"recon_weight={best_probe['recon_weight']}")


if __name__ == "__main__":
    main()
