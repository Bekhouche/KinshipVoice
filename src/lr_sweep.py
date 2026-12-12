"""
Learning-rate sweep of the exploratory architecture at a fixed (lambda, gamma) point.

Usage:
    python src/lr_sweep.py [--frontend] [--anti-collapse] [--grl-lambda] [--recon-weight] [--neg-ratio] [--match-demographics]
"""
import argparse
import json
import os
import time

from evaluate import compute_eer, compute_eer_weighted, dedupe_positive_scores, demographic_probe_accuracy
from pairs_dataset import PairSet, build_label_encoders, load_rows
import train as T

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

LRS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
DISENTANGLE_EPOCHS = 40
HYPERBOLIC_EPOCHS = 15
SEED = 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frontend", required=True, choices=["ecapa", "wavlm", "redimnet"])
    parser.add_argument("--anti-collapse", required=True, choices=["reconstruction", "variance"])
    parser.add_argument("--grl-lambda", type=float, required=True)
    parser.add_argument("--recon-weight", type=float, required=True)
    parser.add_argument("--neg-ratio", type=int, default=1)
    parser.add_argument("--match-demographics", action="store_true",
                         help="Primary protocol: negatives must also match the positive's "
                              "parent country/language (see train.py's identical flag).")
    args = parser.parse_args()

    T.set_seed(SEED)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    embeddings = T.load_embeddings(args.frontend)
    T.EMB_DIM = next(iter(embeddings.values())).shape[0]
    rows = load_rows()
    gender_enc, lang_enc = build_label_encoders(rows)

    train_set = PairSet(rows, embeddings, gender_enc, lang_enc, "train", seed=SEED)
    val_set = PairSet(rows, embeddings, gender_enc, lang_enc, "val", seed=SEED)
    test_set = PairSet(rows, embeddings, gender_enc, lang_enc, "test", seed=SEED)

    train_pc = train_set.parent_child_pairs(neg_ratio=args.neg_ratio, match_demographics=args.match_demographics)
    val_pc = val_set.parent_child_pairs(neg_ratio=args.neg_ratio, match_demographics=args.match_demographics)
    test_pc = test_set.parent_child_pairs(neg_ratio=args.neg_ratio, match_demographics=args.match_demographics)

    train_t = T.build_pc_tensors(train_pc)
    val_t = T.build_pc_tensors(val_pc)
    test_t = T.build_pc_tensors(test_pc)

    results = []
    for i, lr in enumerate(LRS):
        t0 = time.time()
        print(f"\n[{i+1}/{len(LRS)}] lr={lr}")
        T.set_seed(SEED)  # re-seed before every point, per sweep.py's documented fix

        disentangler = T.train_disentangler(
            train_t, len(gender_enc), len(lang_enc), DISENTANGLE_EPOCHS, lr, args.grl_lambda, SEED,
            recon_weight=args.recon_weight, anti_collapse=args.anti_collapse,
        )
        disentangler.eval()

        def residual_fn(x):
            return disentangler(x)["e_res"]

        hyp_model = T.train_hyperbolic(train_t, residual_fn, HYPERBOLIC_EPOCHS, lr, SEED)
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
        row = {"lr": lr, "val_eer": val_eer, "test_eer": test_eer, "seconds": elapsed}
        results.append(row)
        print(f"  -> val_eer={val_eer:.4f} test_eer={test_eer:.4f}  ({elapsed:.1f}s)")

        lr_tag = f"lr_sweep_{args.frontend}_{args.anti_collapse}" + ("_matched" if args.match_demographics else "")
        out_path = os.path.join(RESULTS_DIR, f"{lr_tag}.json")
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    # Selected by VAL EER, not test -- see sweep.py's identical fix.
    best = min(results, key=lambda r: r["val_eer"])
    print(f"\nBest val EER: {best['val_eer']:.4f} (test EER at this point: {best['test_eer']:.4f}) "
          f"at lr={best['lr']} (baseline lr=1e-3 val EER: "
          f"{next(r['val_eer'] for r in results if r['lr'] == 1e-3):.4f})")


if __name__ == "__main__":
    main()
