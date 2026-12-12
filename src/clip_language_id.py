"""
Spoken-language identification (VoxLingua107 ECAPA, SpeechBrain) of every clip.
Writes results/clip_language_id.csv.

Usage:
    python src/clip_language_id.py [--device] [--max-seconds]
"""
import argparse
import csv
import os

import numpy as np
import soundfile as sf
import torch
import torchaudio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS_CSV = os.path.join(ROOT, "data", "kinship_voice_pairs.csv")
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "clip_language_id.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-seconds", type=float, default=30.0)
    args = ap.parse_args()

    from speechbrain.inference.classifiers import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    lid = EncoderClassifier.from_hparams(
        source="speechbrain/lang-id-voxlingua107-ecapa",
        savedir=os.path.join(CACHE_DIR, "pretrained_lid_voxlingua107"),
        run_opts={"device": args.device}, local_strategy=LocalStrategy.COPY)

    rows = list(csv.DictReader(open(SPLITS_CSV, encoding="utf-8")))
    labels = {}
    for r in rows:
        for role in ("parent", "child"):
            p = r.get(f"{role}_audio_path")
            if p:
                labels[p] = (r.get(f"{role}_language_iso") or "").strip()

    done = set()
    if os.path.exists(OUT):
        done = {r["path"] for r in csv.DictReader(open(OUT, encoding="utf-8"))}
    new_file = not os.path.exists(OUT)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "a", newline="", encoding="utf-8") as fo:
        w = csv.writer(fo)
        if new_file:
            w.writerow(["path", "lid_code", "lid_prob", "label_codes"])
        todo = [p for p in labels if p not in done]
        print(f"{len(labels)} clips, {len(done)} done, {len(todo)} to do", flush=True)
        for i, p in enumerate(todo):
            full = os.path.join(ROOT, p.replace("\\", "/"))
            try:
                data, sr = sf.read(full, dtype="float32", always_2d=True)
                if data.size == 0:
                    raise ValueError("empty clip")
                wav = torch.from_numpy(np.ascontiguousarray(data.mean(1)))[None, :]
                if sr != 16000:
                    wav = torchaudio.functional.resample(wav, sr, 16000)
                wav = wav[:, : int(args.max_seconds * 16000)]
                out_prob, score, index, text_lab = lid.classify_batch(wav.to(args.device))
                code = text_lab[0].split(":")[0].strip()
                prob = float(torch.exp(score[0]).item()) if score[0] <= 0 else float(score[0].item())
            except Exception as exc:  # keep going, record the failure
                print(f"FAILED {p}: {exc}", flush=True)
                code, prob = "", float("nan")
            w.writerow([p, code, f"{prob:.4f}", labels[p]])
            if (i + 1) % 200 == 0:
                fo.flush()
                print(f"  {i + 1}/{len(todo)}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
