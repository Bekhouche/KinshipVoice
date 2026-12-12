"""
Controls and attack analyses of the paper, from the outputs of the other scripts:
no-attack rates and thresholds of the attacks, the same-speaker check, probes,
spoken-language control, excluded positives, TAR and different-video confidence
intervals, Holm correction, and the within-group permutation test.
Writes results/analyses_controls_attacks.json.

Usage:
    python src/analyses_controls_attacks.py
"""
import csv
import glob
import json
import math
import os
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import mannwhitneyu

from evaluate import (bootstrap_eer_ci_weighted, compute_eer_weighted, dedupe_positive_scores,
                      eer_threshold, load_trials)
from pairs_dataset import PairSet, build_label_encoders, load_rows

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
TRIALS = os.path.join(RES, "trials")
OUT = {}


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [p, c - h, c + h]


def load_emb(fe):
    return {k: v.float() for k, v in torch.load(os.path.join(HERE, "cache", f"embeddings_{fe}.pt")).items()}


def test_trials(fe, rows, emb, split="test"):
    g, l = build_label_encoders(rows)
    ps = PairSet(rows, emb, g, l, split, seed=0)
    pc = ps.parent_child_pairs(neg_ratio=3, match_demographics=True)
    pid = {id(v): k for k, v in emb.items()}
    trials = []
    for p in pc:
        trials.append({"parent": pid[id(p["parent_emb"])], "child": pid[id(p["child_emb"])],
                       "neg": pid[id(p["neg_child_emb"])], "positive_id": p["positive_id"],
                       "pos": F.cosine_similarity(p["parent_emb"], p["child_emb"], dim=0).item(),
                       "negs": F.cosine_similarity(p["parent_emb"], p["neg_child_emb"], dim=0).item(),
                       "pair_type": p.get("pair_type", ""),
                       "group": (p.get("pair_type", ""), str(p.get("child_gender", ""))),
                       "group_cl": (p.get("pair_type", ""), str(p.get("child_gender", "")),
                                    p.get("parent_country", ""), p.get("parent_language", ""))})
    return ps, pc, trials


def eer_from_trials(trials):
    seen, pos = set(), []
    for t in trials:
        if t["positive_id"] not in seen:
            seen.add(t["positive_id"])
            pos.append(t["pos"])
    neg = [t["negs"] for t in trials]
    if len(pos) < 5 or len(neg) < 5:
        return {"eer": float("nan"), "n_pos": len(pos), "n_neg": len(neg)}
    pos, neg = np.array(pos), np.array(neg)
    point, lo, hi = bootstrap_eer_ci_weighted(pos, neg)
    return {"eer": float(point), "ci": [lo, hi], "n_pos": int(len(pos)), "n_neg": int(len(neg))}


# ---------------------------------------------------------------- attacks
def attacks():
    out = {}
    files = {"freevc": "voice_cloning_attack_matched_n300.json", "xtts": "tts_cloning_attack_matched_n300.json",
             "xtts_lang": "tts_cloning_attack_matched_lang_n300.json", "disguise": "voice_disguise_attack_matched.json"}
    genuine = None
    for name, f in files.items():
        path = os.path.join(RES, f)
        if not os.path.exists(path):
            out[name] = "missing"
            continue
        d = json.load(open(path))
        tau = d["tau_star"]
        neg_all = np.array(d["neg_score_all"])
        thr = {"tau_star": tau}
        for far in (0.01, 0.05):
            s = np.sort(neg_all)[::-1]
            thr[f"far{int(far * 100)}"] = float(s[int(np.floor(far * len(s)))])
        r = {"baseline_eer": d["baseline_eer"], "thresholds": thr}
        ev = d["per_trial"]["evasion"]
        im = d["per_trial"]["impersonation"]
        if name == "disguise":
            r["evasion"] = {}
            for s_ in sorted({t["shift"] for t in ev}):
                sub = [t for t in ev if t["shift"] == s_]
                r["evasion"][str(s_)] = {k: {"no_attack": wilson(sum(t["baseline_score"] < v for t in sub), len(sub)),
                                             "attack": wilson(sum(t["score"] < v for t in sub), len(sub))}
                                         for k, v in thr.items()}
        else:
            r["evasion"] = {k: {"n": len(ev), "no_attack": wilson(sum(t["baseline_score"] < v for t in ev), len(ev)),
                                "attack": wilson(sum(t["score"] < v for t in ev), len(ev))} for k, v in thr.items()}
        r["impersonation"] = {k: {"n": len(im), "no_attack": wilson(sum(t["baseline_score"] > v for t in im), len(im)),
                                  "attack": wilson(sum(t["score"] > v for t in im), len(im))} for k, v in thr.items()}
        if name in ("freevc", "xtts", "xtts_lang"):
            if genuine is None:
                pos_all = np.array(d["pos_score_all"])
                genuine = np.unique(np.round(pos_all, 7))
            r["same_speaker_defence"] = {}
            for q, t_same in (("p95", np.percentile(genuine, 95)), ("p99", np.percentile(genuine, 99)),
                              ("max", genuine.max())):
                acc = sum((t["score"] > tau) and (t["score"] <= t_same) for t in im)
                r["same_speaker_defence"][q] = {
                    "threshold": float(t_same), "genuine_flagged": float((genuine > t_same).mean()),
                    "accepted_with_check": wilson(acc, len(im)),
                    "accepted_without_check": wilson(sum(t["score"] > tau for t in im), len(im))}
        out[name] = r
    OUT["attacks"] = out


# ---------------------------------------------------------------- probes
def probes():
    out = {}
    for f in sorted(glob.glob(os.path.join(RES, "full_*matched*.json"))):
        d = json.load(open(f))
        if "probe_fixed_raw" in d:
            out[os.path.basename(f)[:-5]] = {"raw": d["probe_fixed_raw"], "residual": d.get("probe_fixed_residual"),
                                              "old_probe_gender": d.get("residual_gender_probe_acc", d.get("test_probe_acc"))}
    OUT["probes"] = out


# ---------------------------------------------------------------- clip language
def clip_language(rows):
    lid = {r["path"]: r for r in csv.DictReader(open(os.path.join(RES, "clip_language_id.csv"), encoding="utf-8"))}
    agree = []
    for r in lid.values():
        labels = [c.strip().lower() for c in r["label_codes"].split(",") if c.strip()]
        if labels and r["lid_code"]:
            agree.append(r["lid_code"].lower() in labels)
    out = {"n_clips": len(lid), "n_with_label": len(agree), "agree_with_label": float(np.mean(agree)),
           "top_detected": Counter(r["lid_code"] for r in lid.values()).most_common(10)}
    for fe in ("ecapa", "redimnet"):
        emb = load_emb(fe)
        _, _, trials = test_trials(fe, rows, emb)
        L = lambda p: lid.get(p, {}).get("lid_code", "")
        P = lambda p: float(lid.get(p, {}).get("lid_prob", "nan") or "nan")
        pos_same = {}
        for t in trials:
            pos_same[t["positive_id"]] = L(t["parent"]) == L(t["child"])
        neg_same = [L(t["parent"]) == L(t["neg"]) for t in trials]
        res = {"all": eer_from_trials(trials),
               "pos_same_detected_language": float(np.mean(list(pos_same.values()))),
               "neg_same_detected_language": float(np.mean(neg_same))}
        same3 = [t for t in trials if L(t["parent"]) == L(t["child"]) == L(t["neg"])]
        res["three_clips_same_language"] = eer_from_trials(same3)
        conf = [t for t in same3 if min(P(t["parent"]), P(t["child"]), P(t["neg"])) >= 0.5]
        res["three_clips_same_language_prob05"] = eer_from_trials(conf)
        # matched on detected language: keep negatives whose detected language equals the parent's,
        # and positives whose child shares the parent's detected language
        keep_pos = {k for k, v in pos_same.items() if v}
        m = [t for t in trials if t["positive_id"] in keep_pos and L(t["parent"]) == L(t["neg"])]
        res["detected_language_matched"] = eer_from_trials(m)
        out[fe] = res
    OUT["clip_language"] = out


# ---------------------------------------------------------------- excluded positives
def excluded(rows):
    out = {}
    for fe in ("ecapa", "redimnet"):
        emb = load_emb(fe)
        r_fe = {}
        for split in ("train", "val", "test"):
            ps, pc, trials = test_trials(fe, rows, emb, split)
            retained = {t["positive_id"] for t in trials}
            ret, exc = [], []
            for r in ps.pc_rows:
                a, b = r["parent_audio_path"], r["child_audio_path"]
                if a not in emb or b not in emb:
                    continue
                s = F.cosine_similarity(emb[a], emb[b], dim=0).item()
                (ret if f"{a}|{b}" in retained else exc).append(s)
            r_fe[split] = {"retained_mean": float(np.mean(ret)), "excluded_mean": float(np.mean(exc)),
                           "n_retained": len(ret), "n_excluded": len(exc),
                           "mannwhitney_p": float(mannwhitneyu(ret, exc).pvalue)}
        out[fe] = r_fe
    OUT["excluded_positive_scores"] = out


# ---------------------------------------------------------------- CIs, Holm
def cis():
    out = {}
    tar = {}
    rng = np.random.RandomState(0)
    for fe in ("ecapa", "redimnet"):
        s, l, _, pid = load_trials(os.path.join(TRIALS, f"zero_shot_cosine_matched_{fe}_test_pc.csv"), with_positive_id=True)
        pos, neg = dedupe_positive_scores(np.array(s), np.array(l), pid)
        pos, neg = np.asarray(pos), np.asarray(neg)
        boot = {0.01: [], 0.05: []}
        def tar_at(p, n, far):
            t = np.sort(n)[::-1][int(np.floor(far * len(n)))]
            return float((p > t).mean())
        for _ in range(2000):
            bp, bn = rng.choice(pos, len(pos)), rng.choice(neg, len(neg))
            for far in boot:
                boot[far].append(tar_at(bp, bn, far))
        tar[fe] = {str(far): {"tar": tar_at(pos, neg, far), "ci": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
                   for far, v in boot.items()}
        s, l, _, pid = load_trials(os.path.join(TRIALS, f"zero_shot_cosine_matched_diffvideo_{fe}_test_pc.csv"), with_positive_id=True)
        p2, n2 = dedupe_positive_scores(np.array(s), np.array(l), pid)
        pt, lo, hi = bootstrap_eer_ci_weighted(np.asarray(p2), np.asarray(n2))
        out[f"diffvideo_{fe}"] = {"eer": float(pt), "ci": [lo, hi], "n_pos": len(p2), "n_neg": len(n2)}
    out["tar_at_far"] = tar
    pb = json.load(open(os.path.join(RES, "paired_bootstrap_matched.json")))
    keys = [k for k in pb if isinstance(pb[k], dict) and "two_sided_p_approx" in pb[k]]
    order = sorted(keys, key=lambda k: pb[k]["two_sided_p_approx"])
    m, running, holm = len(order), 0.0, {}
    for i, k in enumerate(order):
        adj = min(1.0, (m - i) * max(pb[k]["two_sided_p_approx"], 1.0 / 2000))
        running = max(running, adj)
        holm[k] = {"p": pb[k]["two_sided_p_approx"], "p_holm": running, "delta": pb[k]["point_delta"],
                   "ci": [pb[k]["ci_lower"], pb[k]["ci_upper"]]}
    out["holm"] = holm
    OUT["ci"] = out


# ---------------------------------------------------------------- permutation null
def permutation(rows):
    out = {}
    for fe, gkey in (("ecapa", "group"), ("redimnet", "group"), ("ecapa", "group_cl"), ("redimnet", "group_cl")):
        emb = load_emb(fe)
        _, pc, trials = test_trials(fe, rows, emb)
        uniq = {}
        for t in trials:
            uniq.setdefault(t["positive_id"], t)
        U = list(uniq.values())
        groups = {}
        for i, t in enumerate(U):
            groups.setdefault(t[gkey], []).append(i)
        neg = np.array([t["negs"] for t in trials])
        P = torch.stack([emb[t["parent"]] for t in U])
        C = torch.stack([emb[t["child"]] for t in U])
        rng = np.random.RandomState(0)
        eers = []
        for _ in range(1000):
            perm = np.arange(len(U))
            for idx in groups.values():
                idx = np.array(idx)
                if len(idx) < 2:
                    continue
                while True:
                    sh = rng.permutation(idx)
                    if not np.any(sh == idx):
                        break
                perm[idx] = sh
            mask = np.zeros(len(U), dtype=bool)
            for idx in groups.values():
                if len(idx) >= 2:
                    mask[np.array(idx)] = True
            fake = F.cosine_similarity(P, C[perm], dim=1).numpy()[mask]
            eers.append(compute_eer_weighted(fake, neg))
        eers = np.array(eers)
        mask = np.zeros(len(U), dtype=bool)
        for idx in groups.values():
            if len(idx) >= 2:
                mask[np.array(idx)] = True
        obs = compute_eer_weighted(np.array([t["pos"] for t in U])[mask], neg)
        out[f"{fe}_{gkey}"] = {"observed_eer": float(obs), "n_permutable": int(sum(len(v) for v in groups.values() if len(v) >= 2)), "null_mean": float(eers.mean()), "null_sd": float(eers.std()),
                   "null_2.5": float(np.percentile(eers, 2.5)), "null_97.5": float(np.percentile(eers, 97.5)),
                   "null_min": float(eers.min()), "p_le_observed": float((np.sum(eers <= obs) + 1) / (len(eers) + 1))}
    OUT["permutation_1000"] = out


if __name__ == "__main__":
    rows = load_rows()
    for name, fn in (("attacks", attacks), ("probes", probes), ("clip_language", lambda: clip_language(rows)),
                     ("excluded", lambda: excluded(rows)), ("ci", cis), ("permutation", lambda: permutation(rows))):
        try:
            fn()
            print("done", name, flush=True)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            OUT[name + "_error"] = repr(exc)
    json.dump(OUT, open(os.path.join(RES, "analyses_controls_attacks.json"), "w"), indent=1)
    print(json.dumps(OUT, indent=1)[:20000])
