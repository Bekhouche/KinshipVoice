"""Round 3: spoofing countermeasure (AASIST, ASVspoof 2019 LA pretrained weights,
github.com/clovaai/aasist) on bona fide clips and on the saved attack audio.

Scores every val/test bona fide clip of the splits CSV and every .wav under
--spoof-dir (layout <kind>/<attack>/<trial>.wav). The score of a clip is the mean
bona fide logit over non-overlapping 64,600-sample windows of its first 30 s
(a clip shorter than one window is tiled, as in the AASIST data loader).
Writes results/cm_scores.csv: path, source, split_or_kind, attack, trial, score.

Usage (conda3.12 env): python cm_aasist.py --spoof-dir DIR [--device cuda]
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch
import torchaudio

AASIST_DIR = os.environ.get("AASIST_DIR", "third_party/aasist")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS_CSV = os.path.join(ROOT, "data", "kinship_voice_pairs.csv")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "cm_scores.csv")
NB = 64600


def load(path, max_s=30.0):
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(np.ascontiguousarray(data.mean(1)))[None, :]
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
    return wav[0, : int(max_s * 16000)].numpy()


def windows(x):
    if len(x) < NB:
        x = np.tile(x, NB // max(len(x), 1) + 1)[:NB]
        return x[None, :]
    n = len(x) // NB
    return x[: n * NB].reshape(n, NB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spoof-dir", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    sys.path.insert(0, AASIST_DIR)
    from models.AASIST import Model
    conf = json.load(open(os.path.join(AASIST_DIR, "config", "AASIST.conf")))
    model = Model(conf["model_config"]).to(args.device)
    model.load_state_dict(torch.load(os.path.join(AASIST_DIR, "models", "weights", "AASIST.pth"),
                                     map_location=args.device))
    model.eval()

    items = []
    seen = set()
    for r in csv.DictReader(open(SPLITS_CSV, encoding="utf-8")):
        if r.get("split") not in ("val", "test"):
            continue
        for role in ("parent", "child"):
            p = r.get(f"{role}_audio_path")
            if p and p not in seen:
                seen.add(p)
                items.append((os.path.join(ROOT, p.replace("\\", "/")), "bonafide", r["split"], "", ""))
    for f in sorted(glob.glob(os.path.join(args.spoof_dir, "*", "*", "*.wav"))):
        kind, attack, name = f.split(os.sep)[-3:]
        items.append((f, "spoof", kind, attack, name[:-4]))
    print(f"{len(items)} files to score", flush=True)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as fo:
        w = csv.writer(fo)
        w.writerow(["path", "source", "split_or_kind", "attack", "trial", "score"])
        for i, (path, src, grp, att, trial) in enumerate(items):
            try:
                x = torch.from_numpy(windows(load(path))).to(args.device)
                with torch.no_grad():
                    _, out = model(x)
                score = float(out[:, 1].mean().item())
            except Exception as exc:
                print(f"FAILED {path}: {exc}", flush=True)
                score = float("nan")
            rel = os.path.relpath(path, ROOT) if src == "bonafide" else os.path.relpath(path, args.spoof_dir)
            w.writerow([rel, src, grp, att, trial, f"{score:.5f}"])
            if (i + 1) % 500 == 0:
                fo.flush()
                print(f"  {i + 1}/{len(items)}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
