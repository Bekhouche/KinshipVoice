"""Run the paper's systems with TysirAI and compare their EER with the paper.

    python scripts/tysirai_paper.py                 # every system (hours on a CPU)
    python scripts/tysirai_paper.py --only affine   # the systems whose name contains "affine"
    python scripts/tysirai_paper.py --zero-shot     # the zero-shot speaker models only

Zero-shot rows: `tysirai.evaluate` of a speaker model on `voice/kinship-matched@v1` and
`voice/kinship-legacy@v1`. Trained rows: the `pairs/1` recipes of the TysirAI voice pack
(`tysirai/packs/voice/recipes`, seed 0), trained on CPU, then evaluated on their protocol.
A zero-shot row must give the paper's EER to three decimals. A trained row must be within
0.03 EER of the paper (the largest gap we measured is 0.023): TysirAI computes its own
embeddings, which match those of the paper to a cosine similarity above 0.9999997, and
training the head amplifies these last-bit differences. The TripletNet of Sun et al. also
differs by design: the paper code standardizes test negatives with the statistics of the
training negatives (a choice that depends on the label), and TysirAI uses the child
statistics for every clip. The script exits with status 1 if a row is out of its bound.
Trained on the embeddings of the paper itself, the heads give its EER exactly; any
recomputed embeddings move them within this bound.

The paper's numbers come with PyTorch 2.7.1 and these settings (README, Run settings):
    OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
The dataset is gated: accept its terms on https://huggingface.co/datasets/Bekhouche/KinshipVoice
and log in (`hf auth login`) before the first run.

Writes one JSON file per row and `summary.json` in --out.
"""
import argparse
import json
import sys
import time
from importlib.resources import files
from pathlib import Path

import tysirai.packs.voice  # noqa: F401  (registers the voice nodes)
from tysirai.core.model import GraphModel
from tysirai.eval.evaluator import evaluate
from tysirai.runs.store import RunStore
from tysirai.train.pairs import train_pairs

MATCHED, LEGACY = "voice/kinship-matched@v1", "voice/kinship-legacy@v1"
SPEAKERS = {"ecapa": "tysirai/ECAPA-Speaker@v1", "redimnet": "tysirai/ReDimNet-B2-Speaker@v1",
            "wavlm": "tysirai/WavLM-XVector-Speaker@v1"}

# Test EER of the paper (main paper Tables III and IV, supplementary Tables of the legacy
# protocol and of the stage ablation), seed 0.
ZERO_SHOT = {("ecapa", MATCHED): 0.394, ("ecapa", LEGACY): 0.302,
             ("redimnet", MATCHED): 0.397, ("redimnet", LEGACY): 0.260,
             ("wavlm", MATCHED): 0.461, ("wavlm", LEGACY): 0.405}
TRAINED = {
    "affine-ecapa-matched": 0.410, "affine-redimnet-matched": 0.410,
    "affine-ecapa-legacy": 0.320, "affine-redimnet-legacy": 0.261,
    "tripletnet-ecapa-matched": 0.431, "tripletnet-redimnet-matched": 0.422,
    "tripletnet-ecapa-legacy": 0.344, "tripletnet-redimnet-legacy": 0.264,
    "full-reconstruction-ecapa-matched": 0.496, "full-variance-ecapa-matched": 0.454,
    "full-reconstruction-redimnet-matched": 0.492, "full-variance-redimnet-matched": 0.482,
    "nullspace-ecapa-matched": 0.495, "nullspace-redimnet-matched": 0.464,
    "nullspace-ecapa-legacy": 0.441, "nullspace-redimnet-legacy": 0.421,
    "hyperbolic-ecapa-matched": 0.504, "hyperbolic-redimnet-matched": 0.486,
    "disentangle-ecapa-matched": 0.476, "disentangle-redimnet-matched": 0.472,
}
TOLERANCE = 0.03  # trained heads: largest EER gap allowed from the paper


def eer_of(run, protocol):
    """The EER the paper reports: unique-positive-weighted on the matched protocol, the ROC
    EER on the legacy one (one negative per positive)."""
    metrics = run.metrics["datasets"]["KinshipVoice"]
    return metrics["eer"] if protocol == MATCHED else metrics["eer_roc"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="runs/tysirai", help="output folder")
    parser.add_argument("--only", default="", help="run the systems whose name contains this text")
    parser.add_argument("--zero-shot", action="store_true", help="zero-shot models only")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--speaker", action="append", default=[], metavar="FE=MODEL",
                        help="another speaker model for a front end, e.g. ecapa=file://staging/ECAPA-Speaker")
    args = parser.parse_args()
    speakers = dict(SPEAKERS, **dict(s.split("=", 1) for s in args.speaker))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    store = RunStore(out / "store")
    rows = []

    for (fe, protocol), paper in ZERO_SHOT.items():
        name = f"zero-shot-{fe}-{protocol.split('-')[1].split('@')[0]}"
        if args.only not in name:
            continue
        run = evaluate(speakers[fe], protocol, device=args.device, store=store, progress=print)
        rows.append({"system": name, "protocol": protocol, "eer": eer_of(run, protocol), "paper": paper,
                     "trained": False})
        print(rows[-1], flush=True)

    recipes = files("tysirai.packs.voice") / "recipes"
    for stem, paper in ([] if args.zero_shot else TRAINED.items()):
        if args.only not in stem:
            continue
        fe = "ecapa" if "-ecapa-" in stem else "redimnet"
        protocol = LEGACY if stem.endswith("-legacy") else MATCHED
        t0 = time.time()
        folder = out / "models" / stem
        if not (folder / "model").is_dir():
            train_pairs(Path(str(recipes / f"{stem}.yaml")), folder, seed=0, device=args.device,
                        slots={"speaker": speakers[fe]}, progress=print)
        run = evaluate(GraphModel.from_pretrained(folder / "model"), protocol, device=args.device,
                       store=store, progress=print)
        rows.append({"system": stem, "protocol": protocol, "eer": eer_of(run, protocol), "paper": paper,
                     "trained": True, "seconds": round(time.time() - t0)})
        print(rows[-1], flush=True)

    failed = []
    for row in rows:
        row["gap"] = round(row["eer"] - row["paper"], 4)
        row["same"] = round(row["eer"], 3) == row["paper"]
        row["passed"] = row["same"] or (row["trained"] and abs(row["gap"]) <= TOLERANCE)
        (out / f"{row['system']}.json").write_text(json.dumps(row, indent=1) + "\n", encoding="utf-8")
        if not row["passed"]:
            failed.append(row["system"])
    (out / "summary.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")

    print(f"\n{'system':40s} {'TysirAI':>8s} {'paper':>6s} {'gap':>7s}")
    for row in rows:
        mark = "" if row["same"] else ("  within bound" if row["passed"] else "  OUT OF BOUND")
        print(f"{row['system']:40s} {row['eer']:8.4f} {row['paper']:6.3f} {row['gap']:+7.4f}{mark}")
    if failed:
        print(f"\n{len(failed)} system(s) out of bound: {', '.join(failed)}")
        sys.exit(1)
    same = sum(r["same"] for r in rows)
    print(f"\nAll {len(rows)} systems pass: {same} give the paper's EER, the others are within {TOLERANCE}.")


if __name__ == "__main__":
    main()
