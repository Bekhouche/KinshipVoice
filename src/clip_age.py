"""Round 3: predicted speaker age (and gender) for every clip, as an age proxy.

KinshipVoice has no birth-date field, so the matched protocol cannot control
speaker age. This script runs audEERING's wav2vec2-large-robust-24-ft-age-gender
model (CC BY-NC-SA 4.0, research use) on the first 30 s of every clip and writes
results/clip_age.csv: path, age (years), p_female, p_male, p_child, label_gender.

Usage (conda3.12 env): python clip_age.py [--device cuda]
"""
import argparse
import csv
import os

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torchaudio
from transformers import Wav2Vec2Processor
from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model, Wav2Vec2PreTrainedModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS_CSV = os.path.join(ROOT, "data", "kinship_voice_pairs.csv")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "clip_age.csv")
MODEL = "audeering/wav2vec2-large-robust-24-ft-age-gender"


class ModelHead(nn.Module):
    def __init__(self, config, num_labels):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.final_dropout)
        self.out_proj = nn.Linear(config.hidden_size, num_labels)

    def forward(self, x):
        return self.out_proj(self.dropout(torch.tanh(self.dense(self.dropout(x)))))


class AgeGenderModel(Wav2Vec2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.wav2vec2 = Wav2Vec2Model(config)
        self.age = ModelHead(config, 1)
        self.gender = ModelHead(config, 3)
        self.post_init()

    def forward(self, input_values):
        h = self.wav2vec2(input_values)[0].mean(dim=1)
        return self.age(h), torch.softmax(self.gender(h), dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-seconds", type=float, default=30.0)
    args = ap.parse_args()

    processor = Wav2Vec2Processor.from_pretrained(MODEL)
    model, info = AgeGenderModel.from_pretrained(MODEL, output_loading_info=True)
    print("loading info:", {k: v for k, v in info.items() if v}, flush=True)
    assert not info["missing_keys"], info["missing_keys"]
    model = model.to(args.device).eval()

    rows = list(csv.DictReader(open(SPLITS_CSV, encoding="utf-8")))
    gender = {}
    for r in rows:
        for role in ("parent", "child"):
            p = r.get(f"{role}_audio_path")
            if p:
                gender[p] = (r.get(f"{role}_gender") or "").strip()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as fo:
        w = csv.writer(fo)
        w.writerow(["path", "age", "p_female", "p_male", "p_child", "label_gender"])
        for i, p in enumerate(gender):
            try:
                data, sr = sf.read(os.path.join(ROOT, p.replace("\\", "/")), dtype="float32", always_2d=True)
                wav = torch.from_numpy(np.ascontiguousarray(data.mean(1)))[None, :]
                if sr != 16000:
                    wav = torchaudio.functional.resample(wav, sr, 16000)
                wav = wav[0, : int(args.max_seconds * 16000)].numpy()
                y = processor(wav, sampling_rate=16000)["input_values"][0].reshape(1, -1)
                with torch.no_grad():
                    age, g = model(torch.from_numpy(y).to(args.device))
                vals = [100 * age.item(), *g[0].tolist()]
            except Exception as exc:
                print(f"FAILED {p}: {exc}", flush=True)
                vals = [float("nan")] * 4
            w.writerow([p] + [f"{v:.4f}" for v in vals] + [gender[p]])
            if (i + 1) % 250 == 0:
                fo.flush()
                print(f"  {i + 1}/{len(gender)}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
