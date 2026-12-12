"""
Leave-one-language-out generalization: holds out each of the five most frequent
non-English languages and compares seen- and unseen-language EER.

Usage:
    python src/crosslingual_generalization.py [--frontend] [--langs] [--include-english] [--systems] [--epochs] [--lr] [--tripletnet-epochs] [--tripletnet-lr] [--seed] [--neg-ratio] [--match-demographics]
"""
import argparse
import json
import os
import random
from collections import defaultdict

import numpy as np
import torch

import train as T
from evaluate import (bootstrap_eer_ci_weighted, compute_eer, dedupe_positive_scores, save_trials)
from pairs_dataset import PairSet, build_label_encoders, load_rows
from sota_tripletnet import TripletLossSOTA, TripletNetSOTA, standardize, train_epoch_sota

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

# The five largest non-English languages (the paper, Section dataset-stats:
# Bengali 10.3%, Hindi 9.9%, Telugu 8.1%, Nepali/Russian 7.1% each, by
# person-slot share). English (42.1%) is deliberately excluded by default --
# holding out the single largest language would starve the training set of
# nearly half its data, confounding "held-out language" with "much less
# training data" rather than isolating the generalization question. Pass
# --langs to override, e.g. to test English anyway with --include-english.
DEFAULT_HELD_OUT_LANGS = ["bn", "hi", "te", "ne", "ru"]

SEEN_TEST_FRAC = 0.15
MIN_TRAIN_PAIRS = 200
MIN_TEST_PAIRS = 30  # below this an EER number is not worth reporting (stratified_analysis.py precedent)


def family_language_map(rows):
    """family_id -> single ISO language code, for families where every row's
    parent/child language resolves to exactly one code; families with more
    than one distinct code (bilingual individuals, rare mixed-language pairs)
    are omitted and counted separately, not guessed at."""
    fam_langs = defaultdict(set)
    for r in rows:
        for col in ("parent_language_iso", "child_language_iso"):
            for code in (r.get(col) or "").split(","):
                code = code.strip().lower()
                if code and not code.startswith("unk:"):
                    fam_langs[r["family_id"]].add(code)
    fam_lang, mixed = {}, 0
    for fam, langs in fam_langs.items():
        if len(langs) == 1:
            fam_lang[fam] = next(iter(langs))
        else:
            mixed += 1
    return fam_lang, mixed


def build_fold(rows, fam_lang, held_out_lang, seed):
    """Returns a new list of shallow row-dict copies with a `split` field
    re-tagged into {clx_train, clx_seen_test, clx_unseen_test}, leaving the
    original CSV rows (and their official train/val/test split) untouched."""
    non_held_out_fams = sorted(fam for fam, lang in fam_lang.items() if lang != held_out_lang)
    rng = random.Random(seed)
    rng.shuffle(non_held_out_fams)
    n_seen_test = max(1, int(len(non_held_out_fams) * SEEN_TEST_FRAC))
    seen_test_fams = set(non_held_out_fams[:n_seen_test])
    train_fams = set(non_held_out_fams[n_seen_test:])
    unseen_test_fams = {fam for fam, lang in fam_lang.items() if lang == held_out_lang}

    new_rows = []
    for r in rows:
        fam = r["family_id"]
        if fam in train_fams:
            new_split = "clx_train"
        elif fam in seen_test_fams:
            new_split = "clx_seen_test"
        elif fam in unseen_test_fams:
            new_split = "clx_unseen_test"
        else:
            continue  # non-monolingual family, excluded from this analysis
        nr = dict(r)
        nr["split"] = new_split
        new_rows.append(nr)
    return new_rows, len(train_fams), len(seen_test_fams), len(unseen_test_fams)


def eval_zero_shot(seen_t, unseen_t):
    seen_scores, seen_labels = T.score_pc("zero_shot_cosine", seen_t)
    unseen_scores, unseen_labels = T.score_pc("zero_shot_cosine", unseen_t)
    return seen_scores, seen_labels, unseen_scores, unseen_labels


def eval_euclidean_affine(train_t, seen_t, unseen_t, epochs, lr, seed):
    model = T.train_euclidean_affine(train_t, epochs, lr, seed)
    seen_scores, seen_labels = T.score_pc("euclidean_affine", seen_t, affine_model=model)
    unseen_scores, unseen_labels = T.score_pc("euclidean_affine", unseen_t, affine_model=model)
    return seen_scores, seen_labels, unseen_scores, unseen_labels


def eval_tripletnet(train_t, seen_t, unseen_t, dim, epochs, lr, seed):
    """Same TripletNetSOTA/TripletLossSOTA/train_epoch_sota port sota_tripletnet.py
    uses on the official split, run here on this fold's custom train partition."""
    train_anchor, seen_anchor, unseen_anchor = standardize(
        train_t["parent_emb"], seen_t["parent_emb"], unseen_t["parent_emb"])
    train_pos, seen_pos, unseen_pos = standardize(
        train_t["child_emb"], seen_t["child_emb"], unseen_t["child_emb"])
    train_neg, seen_neg, unseen_neg = standardize(
        train_t["neg_child_emb"], seen_t["neg_child_emb"], unseen_t["neg_child_emb"])

    model = TripletNetSOTA(input_dim=dim)
    criterion = TripletLossSOTA()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    for _ in range(epochs):
        train_epoch_sota(model, criterion, optimizer, train_anchor, train_pos, train_neg)

    def score(anchor, pos, neg):
        model.eval()
        with torch.no_grad():
            a, p, n = model(anchor), model(pos), model(neg)
            pos_score = -torch.nn.functional.pairwise_distance(a, p)
            neg_score = -torch.nn.functional.pairwise_distance(a, n)
        scores = torch.cat([pos_score, neg_score]).numpy()
        labels = np.concatenate([np.ones(len(pos_score)), np.zeros(len(neg_score))])
        return scores, labels

    seen_scores, seen_labels = score(seen_anchor, seen_pos, seen_neg)
    unseen_scores, unseen_labels = score(unseen_anchor, unseen_pos, unseen_neg)
    return seen_scores, seen_labels, unseen_scores, unseen_labels


def report_system(name, seen_scores, seen_labels, unseen_scores, unseen_labels,
                   seen_pids, unseen_pids):
    """positive_ids let this dedupe a positive's row before computing FRR --
    match_demographics's up-to-neg_ratio-per-positive sampling duplicates a
    positive's row once per sampled negative, the same fix compute_eer_weighted
    already applies to every headline table (a no-op at neg_ratio=1)."""
    seen_pos, seen_neg = dedupe_positive_scores(seen_scores, seen_labels, seen_pids)
    unseen_pos, unseen_neg = dedupe_positive_scores(unseen_scores, unseen_labels, unseen_pids)
    seen_eer, seen_lo, seen_hi = bootstrap_eer_ci_weighted(seen_pos, seen_neg, n_boot=2000, seed=0)
    unseen_eer, unseen_lo, unseen_hi = bootstrap_eer_ci_weighted(unseen_pos, unseen_neg, n_boot=2000, seed=0)
    gap = unseen_eer - seen_eer
    print(f"    {name:<18} seen_test EER={seen_eer:.4f} [{seen_lo:.3f},{seen_hi:.3f}] "
          f"(n_pos={len(seen_pos)}, n_neg={len(seen_neg)})  "
          f"unseen_test EER={unseen_eer:.4f} [{unseen_lo:.3f},{unseen_hi:.3f}] "
          f"(n_pos={len(unseen_pos)}, n_neg={len(unseen_neg)})  "
          f"gap={gap:+.4f}")
    return {
        "seen_test_eer": seen_eer, "seen_test_ci": [seen_lo, seen_hi],
        "seen_test_n_pos": len(seen_pos), "seen_test_n_neg": len(seen_neg),
        "unseen_test_eer": unseen_eer, "unseen_test_ci": [unseen_lo, unseen_hi],
        "unseen_test_n_pos": len(unseen_pos), "unseen_test_n_neg": len(unseen_neg),
        "gap_unseen_minus_seen": gap,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frontend", default="ecapa", choices=["ecapa", "wavlm", "redimnet"])
    parser.add_argument("--langs", default=None,
                         help="Comma-separated ISO 639 codes to hold out one at a time "
                              f"(default: {','.join(DEFAULT_HELD_OUT_LANGS)})")
    parser.add_argument("--include-english", action="store_true",
                         help="Also run the (data-starved) fold holding out English ('en')")
    parser.add_argument("--systems", default="zero_shot,euclidean_affine,tripletnet",
                         help="Comma-separated subset of {zero_shot,euclidean_affine,tripletnet}")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--tripletnet-epochs", type=int, default=5)
    parser.add_argument("--tripletnet-lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--neg-ratio", type=int, default=1)
    parser.add_argument("--match-demographics", action="store_true")
    args = parser.parse_args()

    T.set_seed(args.seed)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    systems = set(args.systems.split(","))

    held_out_langs = args.langs.split(",") if args.langs else list(DEFAULT_HELD_OUT_LANGS)
    if args.include_english and "en" not in held_out_langs:
        held_out_langs.append("en")

    print(f"Loading '{args.frontend}' embeddings...")
    embeddings = T.load_embeddings(args.frontend)
    T.EMB_DIM = next(iter(embeddings.values())).shape[0]
    dim = T.EMB_DIM
    print(f"Embedding dimension: {dim}")

    rows = load_rows()
    gender_enc, lang_enc = build_label_encoders(rows)
    fam_lang, mixed = family_language_map(rows)
    print(f"{len(fam_lang)} monolingual families resolved, {mixed} mixed-language families excluded.\n")

    tag = "_matched" if args.match_demographics else ""
    all_results = {"frontend": args.frontend, "folds": {}}
    for lang in held_out_langs:
        n_fam_with_lang = sum(1 for v in fam_lang.values() if v == lang)
        if n_fam_with_lang == 0:
            print(f"=== held-out language '{lang}': 0 families found in the canonicalized "
                  f"language_iso columns -- skipping (typo, or code not observed in this corpus) ===\n")
            continue

        new_rows, n_train_fam, n_seen_fam, n_unseen_fam = build_fold(rows, fam_lang, lang, args.seed)
        train_set = PairSet(new_rows, embeddings, gender_enc, lang_enc, "clx_train", seed=args.seed)
        seen_set = PairSet(new_rows, embeddings, gender_enc, lang_enc, "clx_seen_test", seed=args.seed)
        unseen_set = PairSet(new_rows, embeddings, gender_enc, lang_enc, "clx_unseen_test", seed=args.seed)

        train_pc = train_set.parent_child_pairs(neg_ratio=args.neg_ratio, match_demographics=args.match_demographics)
        seen_pc = seen_set.parent_child_pairs(neg_ratio=args.neg_ratio, match_demographics=args.match_demographics)
        unseen_pc = unseen_set.parent_child_pairs(neg_ratio=args.neg_ratio, match_demographics=args.match_demographics)

        print(f"=== held-out language '{lang}': {n_train_fam} train families, {n_seen_fam} seen_test "
              f"families, {n_unseen_fam} unseen_test families ===")
        print(f"    parent-child trials -- train: {len(train_pc)*2}, seen_test: {len(seen_pc)*2}, "
              f"unseen_test: {len(unseen_pc)*2}")

        if len(train_pc) * 2 < MIN_TRAIN_PAIRS or len(seen_pc) * 2 < MIN_TEST_PAIRS or len(unseen_pc) * 2 < MIN_TEST_PAIRS:
            print(f"    Skipping '{lang}': not enough pairs for a trustworthy fold "
                  f"(need >={MIN_TRAIN_PAIRS} train, >={MIN_TEST_PAIRS} per test partition).\n")
            continue

        train_t = T.build_pc_tensors(train_pc)
        seen_t = T.build_pc_tensors(seen_pc)
        unseen_t = T.build_pc_tensors(unseen_pc)
        # T.score_pc concatenates [pos; neg] in pc-list order, so repeating
        # each list's positive_ids once matches that layout exactly --
        # shared by every system below since all three score seen_t/unseen_t
        # built from the same seen_pc/unseen_pc list order.
        seen_pids = [p["positive_id"] for p in seen_pc] * 2
        unseen_pids = [p["positive_id"] for p in unseen_pc] * 2

        fold_result = {
            "n_train_families": n_train_fam, "n_seen_test_families": n_seen_fam,
            "n_unseen_test_families": n_unseen_fam,
            "n_train_pairs": len(train_pc), "n_seen_test_pairs": len(seen_pc),
            "n_unseen_test_pairs": len(unseen_pc),
            "systems": {},
        }

        if "zero_shot" in systems:
            s_s, s_l, u_s, u_l = eval_zero_shot(seen_t, unseen_t)
            fold_result["systems"]["zero_shot_cosine"] = report_system(
                "zero_shot_cosine", s_s, s_l, u_s, u_l, seen_pids, unseen_pids)
            save_trials(os.path.join(RESULTS_DIR, "trials", f"crosslingual_{lang}_zero_shot_{args.frontend}_seen{tag}.csv"), s_s, s_l)
            save_trials(os.path.join(RESULTS_DIR, "trials", f"crosslingual_{lang}_zero_shot_{args.frontend}_unseen{tag}.csv"), u_s, u_l)

        if "euclidean_affine" in systems:
            s_s, s_l, u_s, u_l = eval_euclidean_affine(train_t, seen_t, unseen_t, args.epochs, args.lr, args.seed)
            fold_result["systems"]["euclidean_affine"] = report_system(
                "euclidean_affine", s_s, s_l, u_s, u_l, seen_pids, unseen_pids)
            save_trials(os.path.join(RESULTS_DIR, "trials", f"crosslingual_{lang}_euclidean_affine_{args.frontend}_seen{tag}.csv"), s_s, s_l)
            save_trials(os.path.join(RESULTS_DIR, "trials", f"crosslingual_{lang}_euclidean_affine_{args.frontend}_unseen{tag}.csv"), u_s, u_l)

        if "tripletnet" in systems:
            s_s, s_l, u_s, u_l = eval_tripletnet(train_t, seen_t, unseen_t, dim,
                                                  args.tripletnet_epochs, args.tripletnet_lr, args.seed)
            fold_result["systems"]["sota_tripletnet"] = report_system(
                "sota_tripletnet", s_s, s_l, u_s, u_l, seen_pids, unseen_pids)
            save_trials(os.path.join(RESULTS_DIR, "trials", f"crosslingual_{lang}_tripletnet_{args.frontend}_seen{tag}.csv"), s_s, s_l)
            save_trials(os.path.join(RESULTS_DIR, "trials", f"crosslingual_{lang}_tripletnet_{args.frontend}_unseen{tag}.csv"), u_s, u_l)

        print()
        all_results["folds"][lang] = fold_result

    out_path = os.path.join(RESULTS_DIR, f"crosslingual_generalization_{args.frontend}{tag}.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Wrote {out_path}")

    print("\nSummary (unseen_test - seen_test EER gap, positive = worse on the unseen language):")
    for lang, fold in all_results["folds"].items():
        for sys_name, sys_res in fold["systems"].items():
            print(f"  {lang:<4} {sys_name:<18} gap={sys_res['gap_unseen_minus_seen']:+.4f}")


if __name__ == "__main__":
    main()
