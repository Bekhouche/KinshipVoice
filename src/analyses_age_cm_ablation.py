"""
Removal-off ablation (lambda = 0), legacy-protocol trained systems, predicted-age
control, and the AASIST countermeasure on the attack audio.
Writes results/analyses_age_cm_ablation.json.

Usage:
    python src/analyses_age_cm_ablation.py
"""
import csv
import glob
import json
import os
import re

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression

from evaluate import bootstrap_eer_ci_weighted, compute_eer_weighted
from pairs_dataset import load_rows
from analyses_controls_attacks import load_emb, test_trials, wilson

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
RERUN_RES = RES
OUT = {}
norm = lambda p: p.replace("\\", "/")
POINTS = [("ecapa", "reconstruction"), ("ecapa", "variance"), ("redimnet", "reconstruction"), ("redimnet", "variance")]


def seeds(folder, fe, ac, lambda0=False):
    out = []
    tag = f"full_{ac}_lambda0" if lambda0 else f"full_{ac}"
    for f in sorted(glob.glob(os.path.join(folder, f"{tag}_{fe}_matched*.json"))):
        if not re.search(r"_matched(_seed\d)?\.json$", f):
            continue
        d = json.load(open(f))
        out.append((d["test_pc_eer"], d["probe_fixed_residual"]["gender"]["acc"],
                    d["probe_fixed_residual"]["language"]["acc"]))
    return np.array(out)


# ---------------- lambda = 0 ----------------
lam = {}
for fe, ac in POINTS:
    off, on = seeds(RES, fe, ac, lambda0=True), seeds(RERUN_RES, fe, ac)
    lam[f"{fe}_{ac}"] = {
        "n_off": len(off), "n_on": len(on),
        "eer_off": [float(off[:, 0].mean()), float(off[:, 0].std(ddof=1))],
        "eer_on": [float(on[:, 0].mean()), float(on[:, 0].std(ddof=1))],
        "gender_off": [float(off[:, 1].mean()), float(off[:, 1].std(ddof=1))],
        "gender_on": [float(on[:, 1].mean()), float(on[:, 1].std(ddof=1))],
        "language_off": float(off[:, 2].mean()), "language_on": float(on[:, 2].mean()),
        "seed0_eer_off": float(json.load(open(os.path.join(RES, f"full_{ac}_lambda0_{fe}_matched.json")))["test_pc_eer"]),
    }
OUT["lambda0"] = lam

# ---------------- legacy ----------------
ta = json.load(open(os.path.join(RES, "trial_analysis.json")))
OUT["legacy"] = {"selected": json.load(open(os.path.join(RES, "legacy_selected.json"))), "systems": {}}
easiest = {}
for label, e in ta.items():
    if not isinstance(e, dict) or "test_eer" not in e:
        continue
    OUT["legacy"]["systems"][label] = {"eer": e["test_eer"], "ci": [e["ci_lower"], e["ci_upper"]], "n": e["n_trials"]}
    pr = {k: v["eer"] for k, v in e.get("per_relation", {}).items() if v.get("eer") == v.get("eer")}
    if pr:
        best = min(pr, key=pr.get)
        easiest[best] = easiest.get(best, 0) + 1
        OUT["legacy"]["systems"][label]["per_relation"] = pr
OUT["legacy"]["easiest_counts"] = easiest

# ---------------- age proxy ----------------
age = {}
for r in csv.DictReader(open(os.path.join(RES, "clip_age.csv"), encoding="utf-8")):
    if r["age"] != "nan":
        age[norm(r["path"])] = r
A = {p: float(r["age"]) for p, r in age.items()}
g_ok = [(float(r["p_male"]) > float(r["p_female"])) == r["label_gender"].strip().upper().startswith("M")
        for r in age.values() if r["label_gender"].strip()]
rows = load_rows()
pos_test = [(norm(r["parent_audio_path"]), norm(r["child_audio_path"])) for r in rows
            if r["split"] == "test" and r["pair_type"] in ("Father-Son", "Father-Daughter", "Mother-Son", "Mother-Daughter")]
diff = np.array([A[p] - A[c] for p, c in pos_test if p in A and c in A])
allpos = [(norm(r["parent_audio_path"]), norm(r["child_audio_path"])) for r in rows
          if r["pair_type"] in ("Father-Son", "Father-Daughter", "Mother-Son", "Mother-Daughter")]
pa = np.array([A[p] for p, c in allpos if p in A and c in A])
ca = np.array([A[c] for p, c in allpos if p in A and c in A])
age_out = {"n_clips": len(A), "gender_agreement": float(np.mean(g_ok)),
           "mean_age": float(np.mean(list(A.values()))),
           "all_pc_parent_minus_child": {"mean": float((pa - ca).mean()), "frac_parent_older": float((pa > ca).mean()),
                                         "n": int(len(pa)), "spearman": float(spearmanr(pa, ca)[0])},
           "test_pc_parent_minus_child_mean": float(diff.mean())}


def age_feats(trials, key):
    X, y, keep = [], [], []
    for t in trials:
        p, x = norm(t["parent"]), norm(t[key])
        if p in A and x in A:
            X.append([A[p] - A[x], abs(A[p] - A[x]), A[x]])
    return np.array(X)


for fe in ("ecapa", "redimnet"):
    emb = load_emb(fe)
    _, _, tr_test = test_trials(fe, rows, emb, "test")
    _, _, tr_val = test_trials(fe, rows, emb, "val")
    res = {}
    # age-only baseline: logistic regression on (parent - x, |parent - x|, x) trained on val trials
    def xy(trials):
        seen, X, y = set(), [], []
        for t in trials:
            p, c, n = norm(t["parent"]), norm(t["child"]), norm(t["neg"])
            if not (p in A and c in A and n in A):
                continue
            if t["positive_id"] not in seen:
                seen.add(t["positive_id"])
                X.append([A[p] - A[c], abs(A[p] - A[c]), A[c]]); y.append(1)
            X.append([A[p] - A[n], abs(A[p] - A[n]), A[n]]); y.append(0)
        return np.array(X), np.array(y)
    Xv, yv = xy(tr_val)
    Xt, yt = xy(tr_test)
    clf = LogisticRegression(max_iter=1000).fit(Xv, yv)
    s = clf.decision_function(Xt)
    pt, lo, hi = bootstrap_eer_ci_weighted(s[yt == 1], s[yt == 0])
    res["age_only_eer"] = {"eer": float(pt), "ci": [lo, hi], "n_pos": int((yt == 1).sum()), "n_neg": int((yt == 0).sum())}
    # gap distributions
    gp = [abs(A[norm(t["parent"])] - A[norm(t["child"])]) for t in tr_test if norm(t["parent"]) in A and norm(t["child"]) in A]
    gn = [abs(A[norm(t["parent"])] - A[norm(t["neg"])]) for t in tr_test if norm(t["parent"]) in A and norm(t["neg"]) in A]
    res["abs_gap_pos_mean"], res["abs_gap_neg_mean"] = float(np.mean(gp)), float(np.mean(gn))
    # zero-shot EER on trials whose negative child is within k years of the true child
    for k in (5, 10):
        seen, pos, neg = set(), [], []
        for t in tr_test:
            if t["positive_id"] not in seen:
                seen.add(t["positive_id"]); pos.append(t["pos"])
            c, n = norm(t["child"]), norm(t["neg"])
            if c in A and n in A and abs(A[c] - A[n]) <= k:
                neg.append(t["negs"])
        pt, lo, hi = bootstrap_eer_ci_weighted(np.array(pos), np.array(neg))
        res[f"child_age_matched_{k}y"] = {"eer": float(pt), "ci": [lo, hi], "n_pos": len(pos), "n_neg": len(neg)}
    seen, pos, neg = set(), [], []
    for t in tr_test:
        if t["positive_id"] not in seen:
            seen.add(t["positive_id"]); pos.append(t["pos"])
        neg.append(t["negs"])
    res["all_trials_eer"] = float(compute_eer_weighted(np.array(pos), np.array(neg)))
    # does the cosine score of negatives follow the age gap?
    ns = [(abs(A[norm(t["parent"])] - A[norm(t["neg"])]), t["negs"]) for t in tr_test
          if norm(t["parent"]) in A and norm(t["neg"]) in A]
    res["neg_score_vs_abs_gap_spearman"] = float(spearmanr([a for a, _ in ns], [b for _, b in ns])[0])
    age_out[fe] = res
OUT["age"] = age_out

# ---------------- countermeasure ----------------
cm = list(csv.DictReader(open(os.path.join(RES, "cm_scores.csv"), encoding="utf-8")))
bf_val = np.array([float(r["score"]) for r in cm if r["source"] == "bonafide" and r["split_or_kind"] == "val"])
bf_test = np.array([float(r["score"]) for r in cm if r["source"] == "bonafide" and r["split_or_kind"] == "test"])
thr = float(np.percentile(bf_val, 5))
cm_out = {"threshold_5pct_val": thr, "bonafide_test_rejected": float((bf_test < thr).mean()),
          "n_bonafide_val": int(len(bf_val)), "n_bonafide_test": int(len(bf_test)), "kinds": {}}
spoof = {}
for r in cm:
    if r["source"] == "spoof":
        spoof[(r["split_or_kind"], r["attack"], int(r["trial"]))] = float(r["score"])
files = {"vc": "voice_cloning_attack_matched_n300.json", "tts_en": "tts_cloning_attack_matched_n300.json",
         "tts_lang": "tts_cloning_attack_matched_lang_n300.json"}
for kind, fname in files.items():
    d = json.load(open(os.path.join(RES, fname)))
    tau = d["tau_star"]
    genuine = np.unique(np.round(np.array(d["pos_score_all"]), 7))
    t95 = float(np.percentile(genuine, 95))
    neg_all = np.array(d["neg_score_all"])
    tau1 = float(np.percentile(neg_all, 99))
    k_out_thr = {"tau": tau, "tau_far1": tau1, "t95": t95}
    per = d["per_trial"]
    k_out = {"thresholds": k_out_thr}
    for attack in ("evasion", "impersonation"):
        trials = per[attack]
        sc = np.array([spoof.get((kind, attack, t["trial_index"]), np.nan) for t in trials])
        ks = np.array([t["score"] for t in trials])
        ok = ~np.isnan(sc)
        cm_pass = sc >= thr
        all_spoof = sc[ok]
        cm_eer = float(compute_eer_weighted(bf_test, all_spoof)) if ok.sum() > 5 else float("nan")
        n = int(ok.sum())
        if attack == "evasion":
            succ = ks < tau
        else:
            succ = ks > tau
        e = {"n": n, "cm_pass": wilson(int((cm_pass & ok).sum()), n), "cm_eer_vs_bonafide_test": cm_eer,
             "kin_success": wilson(int((succ & ok).sum()), n),
             "kin_and_cm": wilson(int((succ & cm_pass & ok).sum()), n)}
        if attack == "impersonation":
            e["kin_success_far1"] = wilson(int(((ks > tau1) & ok).sum()), n)
            e["kin_far1_and_cm"] = wilson(int(((ks > tau1) & cm_pass & ok).sum()), n)
            e["kin_and_samespk"] = wilson(int((succ & (ks <= t95) & ok).sum()), n)
            e["kin_and_samespk_and_cm"] = wilson(int((succ & (ks <= t95) & cm_pass & ok).sum()), n)
        k_out[attack] = e
    k_out["rates"] = {a: d[a]["success_rate"] for a in ("evasion", "impersonation")}
    cm_out["kinds"][kind] = k_out
OUT["cm"] = cm_out

# legacy pitch-scaling column
vd = json.load(open(os.path.join(RES, "voice_disguise_attack.json")))
OUT["legacy_pitch"] = vd
json.dump(OUT, open(os.path.join(RES, "analyses_age_cm_ablation.json"), "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in OUT.items() if k != "legacy_pitch"}, indent=1, default=float)[:20000])
