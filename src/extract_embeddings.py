"""
Extracts and caches frozen speaker embeddings (ECAPA-TDNN, WavLM with an X-vector
head, ReDimNet, UniSpeech-SAT) for every clip of data/kinship_voice_pairs.csv into
src/cache/.

By default the models are those of TysirAI (https://github.com/tysirai/tysirai), the
same networks and weights as the original libraries (cosine similarity above 0.9999997
on every clip). `--backend original` uses SpeechBrain, transformers and torch.hub
directly, as the paper did.

Usage:
    python src/extract_embeddings.py --frontend ecapa [--backend tysirai|original] [--limit N]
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

TARGET_SR = 16000

FRONTENDS = ("ecapa", "wavlm", "redimnet", "unispeech_sat")


def cache_path(frontend):
    return os.path.join(CACHE_DIR, f"embeddings_{frontend}.pt")


def load_unique_paths(limit=None):
    with open(SPLITS_CSV, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if limit:
        rows = rows[:limit]
    paths = set()
    for r in rows:
        paths.add(r["parent_audio_path"])
        paths.add(r["child_audio_path"])
    return sorted(paths)


def load_wav_tensor(path):
    """Mono, resampled to 16kHz, shape (1, num_samples)."""
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(data.T)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != TARGET_SR:
        wav = torchaudio.functional.resample(wav, sr, TARGET_SR)
    return wav


def load_wav_numpy(path):
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    data = data.mean(axis=1)  # mono
    if sr != TARGET_SR:
        wav = torch.from_numpy(data).unsqueeze(0)
        wav = torchaudio.functional.resample(wav, sr, TARGET_SR)
        data = wav.squeeze(0).numpy()
    return data


class EcapaFrontend:
    dim = 192

    def __init__(self, device="cpu"):
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy
        print("Loading pretrained ECAPA-TDNN (speechbrain/spkrec-ecapa-voxceleb)...")
        self.classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=os.path.join(CACHE_DIR, "pretrained_ecapa"),
            run_opts={"device": device},
            local_strategy=LocalStrategy.COPY,
        )

    def encode(self, path):
        wav = load_wav_tensor(path).to(self.classifier.device)
        with torch.no_grad():
            return self.classifier.encode_batch(wav).squeeze().detach().cpu()


class WavlmFrontend:
    dim = 512

    def __init__(self, device="cpu"):
        from transformers import WavLMForXVector, Wav2Vec2FeatureExtractor
        self.device = device
        print("Loading pretrained WavLM-X-vector (microsoft/wavlm-base-plus-sv)...")
        self.feat_extractor = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
        self.model = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(device)
        self.model.eval()

    def encode(self, path):
        data = load_wav_numpy(path)
        inputs = self.feat_extractor([data], sampling_rate=TARGET_SR, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            return self.model(**inputs).embeddings.squeeze().detach().cpu()


class RedimnetFrontend:
    dim = 192

    def __init__(self, device="cpu"):
        self.device = device
        print("Loading pretrained ReDimNet (IDRnD/ReDimNet, b2/vox2/ptn)...")
        self.model = torch.hub.load("IDRnD/ReDimNet", "ReDimNet", model_name="b2",
                                     train_type="ptn", dataset="vox2", trust_repo=True).to(device)
        self.model.eval()

    def encode(self, path):
        wav = load_wav_tensor(path).to(self.device)
        with torch.no_grad():
            return self.model(wav).squeeze().detach().cpu()


class UnispeechSatFrontend:
    """UniSpeech-SAT with an X-vector head (microsoft/unispeech-sat-base-plus-sv)."""
    dim = 512

    def __init__(self, device="cpu"):
        from transformers import UniSpeechSatForXVector, Wav2Vec2FeatureExtractor
        self.device = device
        print("Loading pretrained UniSpeech-SAT X-vector (microsoft/unispeech-sat-base-plus-sv)...")
        self.feat_extractor = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/unispeech-sat-base-plus-sv")
        self.model = UniSpeechSatForXVector.from_pretrained("microsoft/unispeech-sat-base-plus-sv").to(device)
        self.model.eval()

    def encode(self, path):
        data = load_wav_numpy(path)
        inputs = self.feat_extractor([data], sampling_rate=TARGET_SR, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            return self.model(**inputs).embeddings.squeeze().detach().cpu()


class TysiraiFrontend:
    """A speaker model of the TysirAI voice pack (input `audio`, output `embedding`)."""
    MODELS = {
        "ecapa": "tysirai/ECAPA-Speaker@v1",
        "redimnet": "tysirai/ReDimNet-B2-Speaker@v1",
        "wavlm": "tysirai/WavLM-XVector-Speaker@v1",
        "unispeech_sat": "tysirai/UniSpeechSat-XVector-Speaker@v1",
    }

    def __init__(self, frontend, device="cpu", model=None):
        import tysirai
        import tysirai.packs.voice  # noqa: F401  (registers the speaker nodes)
        from tysirai.data.audio import decode_audio
        name = model or self.MODELS[frontend]
        print(f"Loading {name} (TysirAI)...")
        self.model = tysirai.load(name).eval().to(device)
        self.decode = decode_audio
        self.device = device

    def encode(self, path):
        with torch.no_grad():
            audio = self.decode(path).to(self.device)
            return self.model(audio=[audio])["embedding"][0].detach().cpu()


FRONTEND_CLASSES = {
    "ecapa": EcapaFrontend, "wavlm": WavlmFrontend, "redimnet": RedimnetFrontend,
    "unispeech_sat": UnispeechSatFrontend,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frontend", required=True, choices=FRONTENDS)
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N CSV rows (smoke test)")
    parser.add_argument("--device", default="cpu",
                        help="cpu (as used for the paper) or cuda; GPU embeddings can differ in the last digits")
    parser.add_argument("--backend", default="tysirai", choices=["tysirai", "original"],
                        help="tysirai (default): the TysirAI speaker models; original: the libraries of the paper")
    parser.add_argument("--model", default=None,
                        help="with --backend tysirai: another model name or folder (file://...)")
    args = parser.parse_args()

    os.makedirs(CACHE_DIR, exist_ok=True)
    if args.backend == "tysirai":
        frontend = TysiraiFrontend(args.frontend, device=args.device, model=args.model)
    else:
        frontend = FRONTEND_CLASSES[args.frontend](device=args.device)
    out_path = cache_path(args.frontend)

    paths = load_unique_paths(limit=args.limit)
    print(f"Extracting {args.frontend} embeddings for {len(paths)} unique audio files...")

    embeddings = {}
    if os.path.exists(out_path):
        embeddings = torch.load(out_path)
        print(f"Resuming: {len(embeddings)} embeddings already cached.")

    failed = []
    done = 0
    for path in paths:
        if path in embeddings:
            continue
        full_path = os.path.join(ROOT, path.replace("\\", "/"))
        try:
            embeddings[path] = frontend.encode(full_path)
        except Exception as e:
            failed.append((path, str(e)))
        done += 1
        if done % 200 == 0:
            print(f"  ...{done}/{len(paths)} processed ({len(embeddings)} cached, {len(failed)} failed)", flush=True)
            torch.save(embeddings, out_path)

    torch.save(embeddings, out_path)
    print(f"Done. Cached {len(embeddings)} embeddings to {out_path}")
    print(f"Failed: {len(failed)}")
    for path, err in failed[:10]:
        print(f"  FAILED {path}: {err}")


if __name__ == "__main__":
    main()
