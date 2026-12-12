"""Prepare the released KinshipVoice dataset for this code.

Reads the Hugging Face parquet shards (one row per pair, both clips embedded),
writes every clip once to data/audio/<speaker>_<k>.wav, and writes
data/kinship_voice_pairs.csv, the table that every script reads. The table
joins the released metadata with protocol/pair_annotations.csv: the annotators'
raw country and language strings (used by the label encoders and the
metadata-only baseline), a same-video flag, and an order-preserving family key
(column family_id; the released family code is kept in family_code).

Usage:
    python src/prepare_data.py --hf-dir /path/to/KinshipVoice    # local copy of the dataset repo
    python src/prepare_data.py --from-hub                         # downloads Bekhouche/KinshipVoice
                                                                  # (gated: accept the terms and log in first)
"""
import argparse
import csv
import glob
import os

import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT_CSV = os.path.join(DATA, "kinship_voice_pairs.csv")
ANNOT = os.path.join(ROOT, "protocol", "pair_annotations.csv")
SPLIT_NAMES = {"train": "train", "validation": "val", "test": "test"}
FIELDS = ["pair_id", "family_id", "family_code", "split", "pair_type", "annotator", "parent_speaker", "child_speaker",
          "parent_gender", "child_gender", "parent_country", "child_country", "parent_language",
          "child_language", "parent_country_iso", "child_country_iso", "parent_language_iso",
          "child_language_iso", "parent_audio_path", "child_audio_path", "same_video"]


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--hf-dir", help="local folder of the dataset repo (contains data/*.parquet)")
    g.add_argument("--from-hub", action="store_true", help="download Bekhouche/KinshipVoice first")
    args = ap.parse_args()

    hf_dir = args.hf_dir
    if args.from_hub:
        from huggingface_hub import snapshot_download
        hf_dir = snapshot_download("Bekhouche/KinshipVoice", repo_type="dataset")
    shards = sorted(glob.glob(os.path.join(hf_dir, "data", "*.parquet")))
    if not shards:
        raise SystemExit(f"no parquet shards under {hf_dir}/data")

    annot = {r["pair_id"]: r for r in csv.DictReader(open(ANNOT, encoding="utf-8"))}
    os.makedirs(os.path.join(DATA, "audio"), exist_ok=True)
    rows, written = [], set()
    for shard in shards:
        split = SPLIT_NAMES[os.path.basename(shard).split("-")[0]]
        for rec in pq.read_table(shard).to_pylist():
            a = annot[rec["pair_id"]]
            # family_id: order-preserving key from the protocol (the code sorts families for the
            # grouped probes, the family bootstrap and the resampled splits); family_code: released code
            row = {"pair_id": rec["pair_id"], "family_id": a["family_key"], "family_code": rec["family_id"],
                   "split": split,
                   "pair_type": rec["pair_type"], "annotator": rec["annotator"], "same_video": a["same_video"]}
            for role in ("parent", "child"):
                audio = rec[f"{role}_audio"]
                rel = f"data/audio/{audio['path']}"
                if rel not in written:
                    with open(os.path.join(ROOT, rel), "wb") as f:
                        f.write(audio["bytes"])
                    written.add(rel)
                row.update({f"{role}_speaker": rec[f"{role}_speaker"], f"{role}_gender": rec[f"{role}_gender"],
                            f"{role}_country": a[f"{role}_country_raw"], f"{role}_language": a[f"{role}_language_raw"],
                            f"{role}_country_iso": rec[f"{role}_country"],
                            f"{role}_language_iso": rec[f"{role}_language"], f"{role}_audio_path": rel})
            rows.append(row)
    rows.sort(key=lambda r: r["pair_id"])
    assert len(rows) == len(annot), (len(rows), len(annot))
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} pairs, {len(written)} clips -> {OUT_CSV}")


if __name__ == "__main__":
    main()
