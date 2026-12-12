"""
Same-speaker check against the attacks: rejects any trial whose score is too high
for two different relatives.

Usage:
    python src/same_speaker_check.py [--n-pairs] [--seed] [--match-demographics] [--neg-ratio] [--threads]
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from evaluate import compute_eer_weighted, dedupe_positive_scores, eer_threshold
from extract_embeddings import RedimnetFrontend
from pairs_dataset import PairSet, build_label_encoders, load_rows
from voice_disguise_attack import encode_wav
from voice_cloning_attack import RESULTS_DIR, VC_MODEL_NAME, convert_and_resample, norm_path, wilson_ci
from tts_cloning_attack import TTS_MODEL_NAME, synthesize_and_resample

GENUINE_PERCENTILES = [95, 99, 100]
REDIMNET_LOCAL = os.environ.get("REDIMNET_LOCAL", "")

# torch.hub contacts GitHub to resolve the default branch even when the repo
# is cached; load the cached copy directly so the run works offline.
_hub_load = torch.hub.load


def _hub_load_local(repo_or_dir, *args, **kwargs):
    if repo_or_dir == "IDRnD/ReDimNet" and os.path.isdir(REDIMNET_LOCAL):
        kwargs.pop("trust_repo", None)
        kwargs["source"] = "local"
        return _hub_load(REDIMNET_LOCAL, *args, **kwargs)
    return _hub_load(repo_or_dir, *args, **kwargs)


torch.hub.load = _hub_load_local


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-pairs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--match-demographics", action="store_true")
    parser.add_argument("--neg-ratio", type=int, default=1)
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()
    tag = "_matched" if args.match_demographics else ""
    torch.set_num_threads(args.threads)

    rows = load_rows()
    embeddings = {k: v.float() for k, v in torch.load(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "embeddings_redimnet.pt")).items()}
    gender_enc, lang_enc = build_label_encoders(rows)
    test_set = PairSet(rows, embeddings, gender_enc, lang_enc, "test", seed=0)
    test_pc = test_set.parent_child_pairs(neg_ratio=args.neg_ratio, match_demographics=args.match_demographics)

    parent_emb_all = torch.stack([p["parent_emb"] for p in test_pc])
    child_emb_all = torch.stack([p["child_emb"] for p in test_pc])
    neg_child_emb_all = torch.stack([p["neg_child_emb"] for p in test_pc])
    pos_score_all = F.cosine_similarity(parent_emb_all, child_emb_all, dim=-1).numpy()
    neg_score_all = F.cosine_similarity(parent_emb_all, neg_child_emb_all, dim=-1).numpy()
    all_scores = np.concatenate([pos_score_all, neg_score_all])
    all_labels = np.concatenate([np.ones(len(test_pc)), np.zeros(len(test_pc))])
    positive_ids = [p["positive_id"] for p in test_pc] * 2
    dedup_pos, dedup_neg = dedupe_positive_scores(all_scores, all_labels, positive_ids)
    tau = eer_threshold(np.concatenate([dedup_pos, dedup_neg]),
                        np.concatenate([np.ones(len(dedup_pos)), np.zeros(len(dedup_neg))]))
    baseline_eer = compute_eer_weighted(dedup_pos, dedup_neg)
    print(f"Baseline EER={baseline_eer:.4f}, tau*={tau:.4f}, n_unique_pos={len(dedup_pos)}")

    # Same rng consumption as both attack scripts: evasion sample first, then impersonation.
    rng = np.random.RandomState(args.seed)
    seen, unique_pos_idx = set(), []
    for i, pid in enumerate(positive_ids[:len(test_pc)]):
        if pid not in seen:
            seen.add(pid)
            unique_pos_idx.append(i)
    rng.choice(len(unique_pos_idx), size=min(args.n_pairs, len(unique_pos_idx)), replace=False)
    idx2 = rng.choice(len(test_pc), size=min(args.n_pairs, len(test_pc)), replace=False)

    path_by_emb_id = {id(v): k for k, v in embeddings.items()}
    frontend = RedimnetFrontend()
    from TTS.api import TTS

    trials = []
    for pi in idx2:
        p = test_pc[pi]
        trials.append({
            "trial_index": int(pi),
            "parent_path": path_by_emb_id.get(id(p["parent_emb"])),
            "impostor_path": path_by_emb_id.get(id(p["neg_child_emb"])),
            "baseline_score": float(neg_score_all[pi]),
        })

    for attack, model_name in [("voice_conversion", VC_MODEL_NAME), ("tts_cloning", TTS_MODEL_NAME)]:
        print(f"\nLoading {model_name} on CPU...")
        model = TTS(model_name=model_name, progress_bar=False).to("cpu")
        for k, t in enumerate(trials):
            if t["parent_path"] is None or t["impostor_path"] is None:
                t[attack] = None
                continue
            if attack == "voice_conversion":
                wav = convert_and_resample(model, norm_path(t["impostor_path"]), norm_path(t["parent_path"]))
            else:
                wav = synthesize_and_resample(model, norm_path(t["parent_path"]))
            emb = encode_wav(frontend, wav)
            parent_emb = test_pc[t["trial_index"]]["parent_emb"]
            t[attack] = F.cosine_similarity(parent_emb.unsqueeze(0), emb.unsqueeze(0)).item()
            if (k + 1) % 10 == 0:
                print(f"  {attack}: {k + 1}/{len(trials)}")
        del model

    defense = {}
    for pct in GENUINE_PERCENTILES:
        t_same = float(np.percentile(dedup_pos, pct))
        entry = {"same_speaker_threshold": t_same,
                 "genuine_kin_flagged_rate": float(np.mean(dedup_pos > t_same))}
        for attack in ["voice_conversion", "tts_cloning"]:
            s = np.array([t[attack] for t in trials if t[attack] is not None])
            accepted = s > tau
            flagged = s > t_same
            still = int(np.sum(accepted & ~flagged))
            rate, lo, hi = wilson_ci(still, len(s))
            entry[attack] = {
                "n": int(len(s)),
                "accepted_without_check": int(accepted.sum()),
                "flagged_by_check": int(flagged.sum()),
                "accepted_with_check": still,
                "success_rate_with_check": rate, "ci_lower": lo, "ci_upper": hi,
            }
        defense[f"p{pct}"] = entry
        print(f"\nGenuine-kin percentile {pct}: t_same={t_same:.4f}, "
              f"genuine kin flagged={entry['genuine_kin_flagged_rate']:.3f}")
        for attack in ["voice_conversion", "tts_cloning"]:
            e = entry[attack]
            print(f"  {attack}: accepted {e['accepted_without_check']}/{e['n']} without check, "
                  f"{e['accepted_with_check']}/{e['n']} with check")

    results = {
        "baseline_eer": baseline_eer, "tau_star": tau,
        "genuine_kin_score_stats": {"mean": float(dedup_pos.mean()), "max": float(dedup_pos.max()),
                                    "n": int(len(dedup_pos))},
        "attack_score_stats": {a: {"mean": float(np.mean([t[a] for t in trials if t[a] is not None])),
                                   "min": float(np.min([t[a] for t in trials if t[a] is not None]))}
                               for a in ["voice_conversion", "tts_cloning"]},
        "defense": defense,
        "trials": trials,
    }
    out_path = os.path.join(RESULTS_DIR, f"same_speaker_check{tag}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
