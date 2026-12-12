"""
Language breakdown of the TTS and voice-conversion attacks (English vs own-language
synthesis). Writes results/attack_lang.json.

Usage:
    python src/attack_lang.py
"""
import json
import os

import numpy as np
import torch

from pairs_dataset import load_rows
from analyses_controls_attacks import RES, load_emb, test_trials

rows = load_rows()
emb = load_emb("redimnet")
_, pc, trials = test_trials("redimnet", rows, emb)
lang = {}
for r in rows:
    for role in ("parent", "child"):
        p = r.get(f"{role}_audio_path")
        if p:
            lang[p] = [c.strip() for c in (r.get(f"{role}_language_iso") or "").split(",") if c.strip()]
SUPPORTED = {"en", "hi", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl", "cs", "ar", "zh-cn", "ja", "hu", "ko"}


def group(path, used):
    if used == "hi":
        return "hindi"
    if used != "en" and not used.startswith("en-fallback"):
        return "es_fr"
    if "en" in lang.get(path, []):
        return "english"
    return "unsupported"


en = json.load(open(os.path.join(RES, "tts_cloning_attack_matched_n300.json")))
lg = json.load(open(os.path.join(RES, "tts_cloning_attack_matched_lang_n300.json")))
vc = json.load(open(os.path.join(RES, "voice_cloning_attack_matched_n300.json")))
tau = en["tau_star"]
pos_all = np.array(en["pos_score_all"])
genuine = np.unique(np.round(pos_all, 7))
t95 = np.percentile(genuine, 95)
out = {"tau": tau, "t95": float(t95), "genuine_mean": float(genuine.mean()), "n_genuine": int(len(genuine))}

imp_en = {t["trial_index"]: t for t in en["impersonation_trials"]}
imp_lg = {t["trial_index"]: t for t in lg["impersonation_trials"]}
ev_en = {t["trial_index"]: t for t in en["evasion_trials"]}
ev_lg = {t["trial_index"]: t for t in lg["evasion_trials"]}
out["n_changed_imp"] = sum(t["language"] != "en" for t in imp_lg.values())
out["n_changed_ev"] = sum(t["language"] != "en" for t in ev_lg.values())
out["changed_langs"] = {}
for t in list(imp_lg.values()) + list(ev_lg.values()):
    if t["language"] != "en":
        out["changed_langs"][t["language"]] = out["changed_langs"].get(t["language"], 0) + 1

by = {}
for i, t in imp_en.items():
    g = group(trials[i]["parent"], imp_lg[i]["language"])
    by.setdefault(g, []).append(i)
out["imp_groups"] = {}
for g, idx in by.items():
    s_en = np.array([imp_en[i]["score"] for i in idx])
    s_lg = np.array([imp_lg[i]["score"] for i in idx])
    d = {"n": len(idx), "mean_en_clone": float(s_en.mean()), "mean_own_lang_clone": float(s_lg.mean()),
         "accepted_check_en": int(((s_en > tau) & (s_en <= t95)).sum()),
         "accepted_check_own": int(((s_lg > tau) & (s_lg <= t95)).sum())}
    if g == "hindi":
        diff = s_lg - s_en
        rng = np.random.RandomState(0)
        boots = [rng.choice(diff, len(diff)).mean() for _ in range(2000)]
        d["paired_diff"] = float(diff.mean())
        d["paired_ci"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    out["imp_groups"][g] = d
out["imp_accepted_check_en_total"] = int(sum(((t["score"] > tau) and (t["score"] <= t95)) for t in imp_en.values()))

# evasion: donor (negative child) in Hindi
hi_ev = [i for i, t in ev_lg.items() if t["language"] == "hi"]
if hi_ev:
    rise = np.array([ev_lg[i]["score"] - ev_en[i]["score"] for i in hi_ev])
    rng = np.random.RandomState(0)
    boots = [rng.choice(rise, len(rise)).mean() for _ in range(2000)]
    out["evasion_hindi"] = {"n": len(hi_ev), "mean_rise": float(rise.mean()),
                            "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                            "succeeded_en": int(sum(ev_en[i]["score"] < tau for i in hi_ev)),
                            "succeeded_hi": int(sum(ev_lg[i]["score"] < tau for i in hi_ev))}
out["vc_imp_mean_score"] = float(np.mean([t["score"] for t in vc["per_trial"]["impersonation"]]))
out["xtts_imp_mean_score"] = float(np.mean([t["score"] for t in en["impersonation_trials"]]))
json.dump(out, open(os.path.join(RES, "attack_lang.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
