"""
Zero-shot scores of the positives that the matched protocol excludes.

Usage:
    python src/excluded_population_eer.py
"""
import json
import os

import torch

from evaluate import compute_eer_weighted, bootstrap_eer_ci_weighted
from excluded_population_analysis import classify_rows
from pairs_dataset import PairSet, build_label_encoders, load_rows, norm_gender

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def score_population(rows_subset, pset, frontend_embeddings):
    """One legacy-style (different-family, same relation-type/gender group)
    negative per positive, cosine-scored. Positives with no such negative
    available (tiny groups) are skipped, same as the legacy protocol would."""
    pos_scores, neg_scores = [], []
    for r in rows_subset:
        group_key = (r["pair_type"], norm_gender(r["child_gender"]))
        neg_row = pset._sample_negative_child(r, group_key, draw_index=0)
        if neg_row is None:
            continue
        p_emb = frontend_embeddings[r["parent_audio_path"]]
        c_emb = frontend_embeddings[r["child_audio_path"]]
        n_emb = frontend_embeddings[neg_row["child_audio_path"]]
        pos_scores.append(torch.nn.functional.cosine_similarity(p_emb.unsqueeze(0), c_emb.unsqueeze(0)).item())
        neg_scores.append(torch.nn.functional.cosine_similarity(p_emb.unsqueeze(0), n_emb.unsqueeze(0)).item())
    return pos_scores, neg_scores


def main():
    rows = load_rows()
    retained, self_mismatch, zero_eligible = classify_rows(rows)
    gender_enc, lang_enc = build_label_encoders(rows)

    out = {}
    for frontend in ["ecapa", "redimnet"]:
        cache_path = os.path.join(CACHE_DIR, f"embeddings_{frontend}.pt")
        if not os.path.exists(cache_path):
            continue
        embeddings = {k: v.float() for k, v in torch.load(cache_path).items()}

        # One PairSet per split so _sample_negative_child's family-disjoint,
        # same-split candidate pool matches how every other script in this
        # codebase samples legacy-protocol negatives.
        psets = {split: PairSet(rows, embeddings, gender_enc, lang_enc, split) for split in ("train", "val", "test")}

        results = {}
        for name, subset in [("retained", retained), ("self_mismatch", self_mismatch), ("zero_eligible", zero_eligible)]:
            pos_all, neg_all = [], []
            for split in ("train", "val", "test"):
                split_rows = [r for r in subset if r["split"] == split
                              and r["parent_audio_path"] in embeddings and r["child_audio_path"] in embeddings]
                pos, neg = score_population(split_rows, psets[split], embeddings)
                pos_all.extend(pos)
                neg_all.extend(neg)
            if not pos_all or not neg_all:
                continue
            point, lo, hi = bootstrap_eer_ci_weighted(pos_all, neg_all, n_boot=2000, seed=0)
            results[name] = {
                "n_pos": len(pos_all), "n_neg": len(neg_all),
                "eer": point, "ci_lower": lo, "ci_upper": hi,
            }
            print(f"[{frontend}] {name}: n_pos={len(pos_all)} n_neg={len(neg_all)} "
                  f"EER={point:.4f} [{lo:.4f}, {hi:.4f}]")
        out[frontend] = results

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "excluded_population_eer.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
