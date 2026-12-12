"""
Legacy protocol: picks the best validation point of each legacy sweep and of the
null-space iteration counts, retrains the full system there, and writes
analyze_trials_legacy.py for the legacy comparison table.

Usage:
    python src/legacy_select.py
"""
import glob
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
sel = {}
for fe in ("ecapa", "redimnet"):
    for ac in ("reconstruction", "variance"):
        rows = json.load(open(os.path.join(RES, f"sweep_{fe}_{ac}.json")))
        best = min(rows, key=lambda r: r["val_eer"])
        sel[f"{fe}_{ac}"] = {"grl_lambda": best["grl_lambda"], "recon_weight": best["recon_weight"],
                             "val_eer": best["val_eer"]}
        cmd = [sys.executable, "train.py", "--config", "full", "--frontend", fe, "--anti-collapse", ac,
               "--grl-lambda", str(best["grl_lambda"]), "--recon-weight", str(best["recon_weight"]), "--seed", "0"]
        print(">>>", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=HERE)
    best_it, best_val = None, None
    for f in glob.glob(os.path.join(RES, f"full_nullspace*_{fe}.json")):
        if "matched" in f:
            continue
        m = re.search(r"_iter(\d+)_", os.path.basename(f))
        it = int(m.group(1)) if m else 15
        v = json.load(open(f))["val_pc_eer"]
        if best_val is None or v < best_val:
            best_it, best_val = it, v
    sel[f"{fe}_nullspace"] = {"iterations": best_it, "val_eer": best_val}

src = open(os.path.join(HERE, "analyze_trials.py"), encoding="utf-8").read()
for fe, key in (("ecapa", "ECAPA"), ("redimnet", "ReDimNet")):
    it = sel[f"{fe}_nullspace"]["iterations"]
    tag = "full_nullspace" if it == 15 else f"full_nullspace_iter{it}"
    old = f'("Ours: null-space projection + hyperbolic ({key})", "full_nullspace", "{fe}")'
    assert old in src, old
    src = src.replace(old, f'("Ours: null-space projection + hyperbolic ({key})", "{tag}", "{fe}")')
open(os.path.join(HERE, "analyze_trials_legacy.py"), "w", encoding="utf-8").write(src)
json.dump(sel, open(os.path.join(RES, "legacy_selected.json"), "w"), indent=1)
print(json.dumps(sel, indent=1))
