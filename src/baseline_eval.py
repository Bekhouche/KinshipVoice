"""
Zero-shot cosine scoring on frozen embeddings for every front end (Table III and the
zero-shot rows of Table IV); --exclude-same-video gives the different-video control.

Usage:
    python src/baseline_eval.py [--match-demographics] [--neg-ratio] [--exclude-same-video]
"""
import argparse
import json
import os

import torch

from evaluate import compute_eer, compute_eer_weighted, dedupe_positive_scores, save_trials
from pairs_dataset import PairSet, build_label_encoders, load_rows
from train import build_pc_tensors, score_pc

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

FRONTENDS = ["ecapa", "wavlm", "redimnet", "unispeech_sat"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--match-demographics", action="store_true",
                         help="Primary protocol: negatives must also match the positive's "
                              "parent country/language (see train.py's identical flag).")
    parser.add_argument("--neg-ratio", type=int, default=1)
    parser.add_argument("--exclude-same-video", action="store_true",
                         help="Controlled sub-evaluation: also drop positives whose parent/child "
                              "clips share one YouTube video (see pairs_dataset.py's identical flag) "
                              "-- checks whether headline EER depends on a shared-recording-context "
                              "confound the family-label permutation check cannot detect.")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = load_rows()
    all_results = {}
    tag = "zero_shot_cosine_matched" if args.match_demographics else "zero_shot_cosine"
    if args.exclude_same_video:
        tag += "_diffvideo"

    for fe in FRONTENDS:
        cache_path = os.path.join(CACHE_DIR, f"embeddings_{fe}.pt")
        if not os.path.exists(cache_path):
            print(f"[{fe}] no cache found at {cache_path}, skipping")
            continue

        embeddings = {k: v.float() for k, v in torch.load(cache_path).items()}
        gender_enc, lang_enc = build_label_encoders(rows)

        val_set = PairSet(rows, embeddings, gender_enc, lang_enc, "val")
        test_set = PairSet(rows, embeddings, gender_enc, lang_enc, "test")
        val_pc = val_set.parent_child_pairs(neg_ratio=args.neg_ratio, match_demographics=args.match_demographics,
                                             exclude_same_video=args.exclude_same_video)
        test_pc = test_set.parent_child_pairs(neg_ratio=args.neg_ratio, match_demographics=args.match_demographics,
                                               exclude_same_video=args.exclude_same_video)

        if not val_pc or not test_pc:
            print(f"[{fe}] not enough embedded pairs yet ({len(embeddings)} cached), skipping")
            continue

        val_t = build_pc_tensors(val_pc)
        test_t = build_pc_tensors(test_pc)

        val_scores, val_labels = score_pc("zero_shot_cosine", val_t)
        test_scores, test_labels = score_pc("zero_shot_cosine", test_t)

        eers = {}
        for split_name, pc_pairs, scores, labels in (
            ("val", val_pc, val_scores, val_labels), ("test", test_pc, test_scores, test_labels),
        ):
            pair_types = [p["pair_type"] for p in pc_pairs] * 2
            positive_ids = [p["positive_id"] for p in pc_pairs] * 2
            if args.match_demographics:
                pos_scores, neg_scores = dedupe_positive_scores(scores, labels, positive_ids)
                eers[split_name] = compute_eer_weighted(pos_scores, neg_scores)
                eers[f"{split_name}_naive_duplicated"] = compute_eer(scores, labels)
                eers[f"{split_name}_n_unique_positives"] = len(pos_scores)
                eers[f"{split_name}_n_negatives"] = len(neg_scores)
            else:
                eers[split_name] = compute_eer(scores, labels)
            save_trials(
                os.path.join(RESULTS_DIR, "trials", f"{tag}_{fe}_{split_name}_pc.csv"),
                scores, labels, pair_types=pair_types, extra={"positive_id": positive_ids},
            )
        val_eer, test_eer = eers["val"], eers["test"]

        print(f"[{fe}] embeddings cached: {len(embeddings)} | val pairs: {len(val_pc)} | "
              f"test pairs: {len(test_pc)}")
        print(f"[{fe}] zero-shot cosine strict-KV EER -- val: {val_eer:.4f}  test: {test_eer:.4f}")

        all_results[fe] = {
            "embeddings_cached": len(embeddings),
            "val_pairs": len(val_pc),
            "test_pairs": len(test_pc),
            "val_eer": val_eer,
            "test_eer": test_eer,
        }
        if args.match_demographics:
            all_results[fe]["val_eer_naive_duplicated"] = eers["val_naive_duplicated"]
            all_results[fe]["test_eer_naive_duplicated"] = eers["test_naive_duplicated"]
            all_results[fe]["val_n_unique_positives"] = eers["val_n_unique_positives"]
            all_results[fe]["test_n_unique_positives"] = eers["test_n_unique_positives"]
            all_results[fe]["val_n_negatives"] = eers["val_n_negatives"]
            all_results[fe]["test_n_negatives"] = eers["test_n_negatives"]
        if args.match_demographics:
            all_results[fe]["match_demographics_stats"] = {
                "val": {"excluded": val_set.last_match_excluded, "total": val_set.last_match_total,
                        "self_mismatch_excluded": val_set.last_self_mismatch_excluded},
                "test": {"excluded": test_set.last_match_excluded, "total": test_set.last_match_total,
                         "self_mismatch_excluded": test_set.last_self_mismatch_excluded},
            }
        all_results[fe]["same_video_excluded"] = {
            "val": val_set.last_same_video_excluded, "test": test_set.last_same_video_excluded,
        }

    out_name = "frontend_baselines_matched.json" if args.match_demographics else "frontend_baselines.json"
    if args.exclude_same_video:
        out_name = out_name.replace(".json", "_diffvideo.json")
    out_path = os.path.join(RESULTS_DIR, out_name)
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nWrote comparison to {out_path}")


if __name__ == "__main__":
    main()
