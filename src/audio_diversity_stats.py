"""
Clip duration and SNR-proxy statistics of the corpus.

Usage:
    python src/audio_diversity_stats.py
"""
import csv
import json
import os

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS_CSV = os.path.join(ROOT, "data", "kinship_voice_pairs.csv")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

FRAME_MS = 20
EPS = 1e-10


def frame_energy_snr_db(wav, sr):
    frame_len = int(sr * FRAME_MS / 1000)
    n_frames = len(wav) // frame_len
    if n_frames < 5:
        return float("nan")
    frames = wav[:n_frames * frame_len].reshape(n_frames, frame_len)
    energies = np.mean(frames.astype(np.float64) ** 2, axis=1)
    noise = np.percentile(energies, 10) + EPS
    signal = np.percentile(energies, 90) + EPS
    return float(10 * np.log10(signal / noise))


def main():
    with open(SPLITS_CSV, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    unique_paths = sorted({r[col] for r in rows for col in ("parent_audio_path", "child_audio_path") if r[col]})
    print(f"{len(unique_paths)} unique audio clips to measure")

    durations, snrs = [], []
    missing = 0
    for i, rel_path in enumerate(unique_paths):
        # CSV paths use Windows backslash separators, which os.path.join
        # silently fails to resolve on Linux (see diarization_audit.py's
        # identical fix).
        full_path = os.path.join(ROOT, rel_path.replace("\\", "/"))
        if not os.path.exists(full_path):
            missing += 1
            continue
        wav, sr = sf.read(full_path, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        durations.append(len(wav) / sr)
        snrs.append(frame_energy_snr_db(wav, sr))
        if (i + 1) % 1000 == 0:
            print(f"  ...{i + 1}/{len(unique_paths)}")

    durations = np.array(durations)
    snrs = np.array([s for s in snrs if not np.isnan(s)])

    def summary(x):
        return {
            "n": int(len(x)), "min": float(np.min(x)), "p10": float(np.percentile(x, 10)),
            "median": float(np.median(x)), "mean": float(np.mean(x)),
            "p90": float(np.percentile(x, 90)), "max": float(np.max(x)), "std": float(np.std(x)),
        }

    results = {
        "n_clips_measured": len(durations), "n_missing_files": missing,
        "duration_seconds": summary(durations),
        "snr_proxy_db": summary(snrs),
    }
    print(json.dumps(results, indent=2))

    out_path = os.path.join(RESULTS_DIR, "audio_diversity_stats.json")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
