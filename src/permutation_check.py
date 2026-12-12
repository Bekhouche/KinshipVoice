"""
Family-label permutation: replaces every true child by a random other child of the
same relation type and gender; the EER should go to chance.

Usage:
    python src/permutation_check.py [--frontend] [--seed] [--match-demographics]
"""
import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

from evaluate import compute_eer, save_trials
from pairs_dataset import PARENT_CHILD_TYPES, iso_demographics_match, norm_gender

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS_CSV = os.path.join(ROOT, "data", "kinship_voice_pairs.csv")


def load_rows():
    import csv
    with open(SPLITS_CSV, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def derangement(n, rng):
    """A permutation of range(n) with no fixed points (n >= 2). Retries a
    plain shuffle until no fixed point survives -- fine for the small group
    sizes here."""
    idx = list(range(n))
    if n < 2:
        return idx
    for _ in range(50):
        rng.shuffle(idx)
        if all(idx[i] != i for i in range(n)):
            return idx
    for i in range(n):  # fallback: cyclic shift, guaranteed no fixed point for n>=2
        idx[i] = (i + 1) % n
    return idx


def run_split(rows, embeddings, split, seed=0, match_demographics=False):
    """match_demographics=True mirrors pairs_dataset.py's primary protocol:
    both the fake-positive derangement AND the negative draw are restricted
    to rows sharing the anchor's parent country/language on canonicalized
    ISO fields (matched on the candidate's CHILD fields, exactly as
    pairs_dataset.py's _sample_matched_negative_children does, via the same
    iso_demographics_match helper -- fixed 2026-08-16 from an earlier
    version that matched on raw strings), the anchor itself must be
    self-matched (its own child's ISO country/language must equal its own
    parent's, mirroring pairs_dataset.py's parent_child_pairs precondition
    fix), and anchors with no eligible match are excluded rather than
    force-matched."""
    rng = random.Random(seed)
    pc_rows = [
        r for r in rows
        if r["split"] == split and r["pair_type"] in PARENT_CHILD_TYPES
        and r["parent_audio_path"] in embeddings and r["child_audio_path"] in embeddings
    ]
    by_group = {}
    for r in pc_rows:
        key = (r["pair_type"], norm_gender(r["child_gender"]))
        by_group.setdefault(key, []).append(r)

    pos_scores, neg_scores = [], []
    pos_pair_types, neg_pair_types = [], []
    n_excluded = 0
    for key, group_rows in by_group.items():
        if not match_demographics:
            n = len(group_rows)
            if n < 2:
                continue
            perm = derangement(n, rng)
            for i in range(n):
                parent_emb = embeddings[group_rows[i]["parent_audio_path"]]
                fake_child_emb = embeddings[group_rows[perm[i]]["child_audio_path"]]
                pos_scores.append(F.cosine_similarity(parent_emb, fake_child_emb, dim=0).item())
                pos_pair_types.append(group_rows[i]["pair_type"])

                # Real negative: a different-family row from the same group (unchanged from pairs_dataset.py).
                for _ in range(20):
                    cand = rng.choice(group_rows)
                    if cand["family_id"] != group_rows[i]["family_id"]:
                        neg_child_emb = embeddings[cand["child_audio_path"]]
                        neg_scores.append(F.cosine_similarity(parent_emb, neg_child_emb, dim=0).item())
                        neg_pair_types.append(group_rows[i]["pair_type"])
                        break
            continue

        # Matched protocol: for each anchor row, both the fake-positive child
        # and the negative child must come from a DIFFERENT family whose
        # CHILD country/language ISO fields match the anchor's PARENT's, and
        # the anchor itself must be self-matched (same precondition as the
        # real primary protocol) before it is eligible at all.
        for anchor in group_rows:
            if not iso_demographics_match(anchor, "parent", anchor, "child"):
                n_excluded += 1
                continue
            eligible = [
                c for c in group_rows
                if c["family_id"] != anchor["family_id"]
                and iso_demographics_match(anchor, "parent", c, "child")
            ]
            if len(eligible) < 2:
                n_excluded += 1
                continue
            rng.shuffle(eligible)
            fake_pos_row, neg_row = eligible[0], eligible[1]
            parent_emb = embeddings[anchor["parent_audio_path"]]
            pos_scores.append(F.cosine_similarity(
                parent_emb, embeddings[fake_pos_row["child_audio_path"]], dim=0).item())
            pos_pair_types.append(anchor["pair_type"])
            neg_scores.append(F.cosine_similarity(
                parent_emb, embeddings[neg_row["child_audio_path"]], dim=0).item())
            neg_pair_types.append(anchor["pair_type"])

    scores = np.array(pos_scores + neg_scores)
    labels = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    pair_types = pos_pair_types + neg_pair_types
    if match_demographics:
        print(f"  [match_demographics] {n_excluded} anchors excluded (need >=2 eligible "
              f"different-family, matched candidates for a fake-positive + a negative)")
    return scores, labels, pair_types


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frontend", required=True, choices=["ecapa", "wavlm", "redimnet"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--match-demographics", action="store_true",
                         help="Primary protocol: fake-positive and negative both drawn from a "
                              "different family matching the anchor's parent country/language "
                              "(see train.py's identical flag).")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = load_rows()
    embeddings = {k: v.float() for k, v in torch.load(
        os.path.join(CACHE_DIR, f"embeddings_{args.frontend}.pt")).items()}

    tag = "permuted_null_matched" if args.match_demographics else "permuted_null"
    results = {"frontend": args.frontend}
    for split in ("val", "test"):
        scores, labels, pair_types = run_split(
            rows, embeddings, split, seed=args.seed, match_demographics=args.match_demographics)
        eer = compute_eer(scores, labels)
        results[f"{split}_pc_eer"] = eer
        results[f"{split}_n_trials"] = len(scores)
        print(f"[{args.frontend}] {split} permuted-null strict-KV EER: {eer:.4f} (n={len(scores)}, expect ~0.5)")
        save_trials(
            os.path.join(RESULTS_DIR, "trials", f"{tag}_{args.frontend}_{split}_pc.csv"),
            scores, labels, pair_types=pair_types,
        )

    out_path = os.path.join(RESULTS_DIR, f"{tag}_{args.frontend}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
