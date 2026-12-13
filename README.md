# KinshipVoice: code

Evaluation code of **KinshipVoice**, an in-the-wild, multilingual audio dataset and
family-disjoint benchmark for speaker kinship verification: deciding whether two
speakers are relatives from their voices alone. The dataset has 2,896 parent-child and
sibling pairs (4,475 clips, 3,884 speakers, 1,460 families) from public YouTube
recordings in 63 countries and 46 languages.

This repository contains:

- the **demographics-matched protocol** of the paper, with the exact negatives used in
  the paper (`protocol/`);
- zero-shot scoring on frozen speaker embeddings (ECAPA-TDNN, WavLM, ReDimNet,
  UniSpeech-SAT) and the
  metadata-only baseline;
- the trained systems: a reproduction of Sun et al. (2024), a Euclidean affine
  projection, and the exploratory disentanglement and hyperbolic architecture with its
  null-space variant;
- the controls, generalization checks and attacks (pitch-scaling, voice conversion,
  TTS cloning, with an AASIST countermeasure) reported in the paper;
- one script that runs everything in order (`scripts/reproduce_paper.sh`).

The code is built on [TysirAI](https://github.com/tysirai/tysirai). The two protocols, the
speaker models and every trained system of the paper are part of its voice pack: they are
evaluated with `tysirai evaluate` and trained with `tysirai train`, and
`scripts/tysirai_paper.py` compares what TysirAI gives with the paper's numbers. The scripts in
`src/` cover what TysirAI does not (controls, attacks, countermeasure, language and age
models, bootstraps, region and split analyses); they read embeddings computed with the
TysirAI speaker models.

The dataset itself is distributed only through Hugging Face, with gated access:
<https://huggingface.co/datasets/Bekhouche/KinshipVoice>.

## Installation

```bash
git clone https://github.com/Bekhouche/KinshipVoice.git
cd KinshipVoice
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # TysirAI with its audio extra, and the scripts' needs
```

The attack scripts need `coqui-tts` (FreeVC24 and XTTS-v2), which is easier to install in
a second environment (see `requirements.txt`). The countermeasure needs a checkout of
[AASIST](https://github.com/clovaai/aasist), which contains its pretrained weights:
`git clone https://github.com/clovaai/aasist third_party/aasist`.

## With TysirAI

Accept the terms of use on the dataset page, log in (`hf auth login`), and point TysirAI at a
local copy of the dataset repository (or let it download the files):

```bash
hf download Bekhouche/KinshipVoice --repo-type dataset --local-dir data/hf
tysirai data scan data/hf                       # recognizes tysirai/KinshipVoice-Kinship@v1
```

Zero-shot speaker models (Table III of the paper):

```bash
tysirai evaluate tysirai/ECAPA-Speaker@v1 --protocol voice/kinship-matched@v1
tysirai evaluate tysirai/ReDimNet-B2-Speaker@v1 --protocol voice/kinship-legacy@v1
```

Trained systems: each system of the paper is a `pairs/1` recipe of the voice pack, which trains
the head on frozen speaker embeddings with the paper's training triplets and settings:

```bash
RECIPES=$(python -c "from importlib.resources import files; print(files('tysirai.packs.voice') / 'recipes')")
ls $RECIPES                                      # affine, tripletnet, full, nullspace, ... per front end and protocol
tysirai train $RECIPES/affine-ecapa-matched.yaml --out runs/affine-ecapa --seed 0
tysirai evaluate file://runs/affine-ecapa/model --protocol voice/kinship-matched@v1
```

Every system at once, compared with the paper (exit status 1 if a number is out of bound):

```bash
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 python scripts/tysirai_paper.py
```

The zero-shot models give the paper's EER. The trained heads are within 0.03 EER of it (0.023
at most in our run): TysirAI computes its own embeddings, which match those of the paper to a
cosine similarity above 0.9999997, and training a head amplifies these last-bit differences.
Trained on the paper's own embeddings, with PyTorch 2.7.1 and these thread settings, the heads
give its EER exactly, except the TripletNet of Sun et al.: the paper code standardizes test
negatives with the statistics of the training negatives, which depends on the label, while
TysirAI uses the child statistics for every clip (up to 0.006 EER apart). To evaluate your own
model, give it the output `prediction` (a speaker embedding, scored by cosine) or the outputs
`left` and `right` with a `score` method, and run `tysirai evaluate` on the two protocols. See
the TysirAI documentation:
[protocols](https://github.com/tysirai/tysirai/blob/main/docs/protocols.md), [voice
models](https://github.com/tysirai/tysirai/blob/main/docs/voice-models.md) and
[training](https://github.com/tysirai/tysirai/blob/main/docs/training.md).

## Data for the scripts of `src/`

1. Accept the terms of use on the dataset page and log in (`huggingface-cli login`).
2. Write the clips and the pair table used by every script:

```bash
python src/prepare_data.py --from-hub
# or, with a local copy of the dataset repository:
python src/prepare_data.py --hf-dir /path/to/KinshipVoice
```

This creates `data/audio/` (one 16 kHz WAV file per clip) and
`data/kinship_voice_pairs.csv` (one row per pair). The pair table joins the released
metadata with `protocol/pair_annotations.csv`, which holds the annotators' raw country
and language strings (used by the label encoders and the metadata-only baseline), a
flag for pairs whose two clips come from the same video, and an order-preserving family
key. In the pair table, `family_id` is that key (the code sorts families for the grouped
probes, the family bootstrap and the resampled splits, and the key keeps the order of the
paper's runs) and `family_code` is the family code of the released dataset.

The audio is not openly licensed. Use it only under the data use agreement of the
dataset: in particular, do not try to identify the speakers, and do not release speech
synthesized in their voices (the attack scripts keep generated audio local).

## Scripts of `src/`

```bash
python src/extract_embeddings.py --frontend ecapa       # TysirAI model; add --device cuda on a GPU
python src/extract_embeddings.py --frontend redimnet
python src/extract_embeddings.py --frontend wavlm
python src/extract_embeddings.py --frontend unispeech_sat
python src/baseline_eval.py --match-demographics --neg-ratio 3   # primary protocol
python src/baseline_eval.py                                      # legacy protocol
python src/demographics_baseline.py                              # metadata only, no audio
```

`extract_embeddings.py` uses the TysirAI speaker models by default (`tysirai/ECAPA-Speaker@v1`,
...), which match the original libraries to a cosine similarity above 0.9999997 on every clip;
`--backend original` uses SpeechBrain, transformers and torch.hub directly, as the paper did.
Results are written to `src/results/`, per-trial scores to `src/results/trials/`.
With the released data, zero-shot cosine gives the test EER of the paper:

| Front end | Primary (matched) protocol | Legacy protocol |
|---|---|---|
| ECAPA-TDNN | 0.394 | 0.302 |
| WavLM (X-vector head) | 0.461 | 0.405 |
| ReDimNet | 0.397 | 0.260 |

and the metadata-only rule reaches 0.122 test EER under the legacy protocol.

## Evaluation protocol

In TysirAI, the two protocols are `voice/kinship-matched@v1` and `voice/kinship-legacy@v1`
(the same trials, from seed 0 of `protocol/negatives.csv.gz`).

- **Strict, family-disjoint.** The two clips of a trial always come from different
  speakers, and the train, validation and test splits (70/15/15) share no family.
  Parent-child and sibling pairs are scored separately; the test split has only 5
  sibling pairs, so the paper reports parent-child results.
- **Primary protocol (demographics-matched).** A positive is kept only if parent and
  child share their ISO country and at least one ISO language. Each positive gets up to
  three negatives: children of other families of the same split, relation type and
  child gender, who also share the parent's country and language. Metadata then carries
  no information about the label. Use `--match-demographics --neg-ratio 3`.
- **Legacy protocol.** One negative per positive, matched on relation type and child
  gender only. It is kept as a diagnostic: comparing the two protocols measures the
  demographic shortcut.
- **Metric.** EER with each unique positive counted once in the false reject rate and
  all negatives pooled in the false accept rate, with 95% bootstrap confidence intervals
  (2,000 resamples), plus TAR at FAR = 1%, 5% and 10%.
- **Negatives.** For the official splits and seeds 0 to 4, `src/pairs_dataset.py` reads
  the negatives from `protocol/negatives.csv.gz`, which lists exactly those of the paper.
  For other splits (resampled splits, held-out languages) it ranks candidates by a hash
  of the seed and the two pair codes, so the selection does not depend on the order or
  size of the candidate pool.

To evaluate your own system, score the trials returned by
`PairSet(...).parent_child_pairs(neg_ratio=3, match_demographics=True)` on the test
split, and compute the EER with `evaluate.compute_eer_weighted` after
`evaluate.dedupe_positive_scores`, as `src/baseline_eval.py` does.

## Reproducing the paper

```bash
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 \
PY=python PY_TTS=/path/to/tts-env/bin/python AASIST_DIR=third_party/aasist \
    bash scripts/reproduce_paper.sh
```

**Run settings.** The trained systems of the paper were run on the CPU with PyTorch 2.7.1,
8 PyTorch threads (`OMP_NUM_THREADS=8`, `MKL_NUM_THREADS=8`) and one OpenBLAS thread
(`OPENBLAS_NUM_THREADS=1`). With these settings, the same seed gives the same weights. The
thread counts matter: the number of PyTorch threads changes the trained weights in the last
bits, and with several OpenBLAS threads the logistic regressions of the null-space
projection are not even repeatable from one run to the next. Another PyTorch version or
thread count moves the adversarial and null-space systems by up to about 0.02 EER.

The script lists every run in order. The main correspondences are:

| Result | Scripts |
|---|---|
| Zero-shot front ends (Table III), metadata-only rule, legacy comparison | `baseline_eval.py`, `demographics_baseline.py`, `mutual_information_analysis.py` |
| RQ1 controls (permutation, different video, SNR, spoken language) | `permutation_check.py`, `baseline_eval.py --exclude-same-video`, `snr_quartile_analysis.py`, `clip_language_id.py`, `analyses_controls_attacks.py` |
| System comparison (Table IV), probes, paired tests, TAR | `train.py`, `train_nullspace.py`, `sota_tripletnet.py`, `analyze_trials_matched.py`, `paired_bootstrap.py`, `tar_at_far.py` |
| Sweeps, seeds, ablations, removal off (lambda = 0) | `sweep.py`, `lr_sweep.py`, `train.py`, `analyses_age_cm_ablation.py` |
| Attacks (Table V) and the countermeasure | `voice_disguise_attack.py`, `voice_cloning_attack.py`, `tts_cloning_attack.py`, `cm_aasist.py`, `attack_lang.py` |
| Languages, splits, regions | `crosslingual_generalization.py`, `repeated_split_eval.py`, `region_fairness_analysis.py`, `region_fairness_matched_resample.py` |
| Predicted-age control | `clip_age.py`, `analyses_age_cm_ablation.py` |
| Figures | `make_figures.py` |

How exactly the numbers come back:

- **Zero-shot scoring, the metadata-only rule and the protocol counts** reproduce the
  paper to the last digit from the released data (checked with this repository: the
  re-extracted embeddings agree with those of the paper to a cosine similarity above
  0.99999).
- **Trained systems** reproduce to the last digit, probes and family bootstrap included,
  when given the paper's embeddings. Embeddings re-extracted with other library versions
  differ in the fifth decimal, which moves the Euclidean affine baseline by at most one
  trial but the adversarial and null-space systems by up to about 0.025 EER, within their
  seed-to-seed spread. Run them on the CPU (`CUDA_VISIBLE_DEVICES=""`), as in the paper.
- **Resampled splits and held-out languages** use the hash fallback for negatives, so
  their per-fold numbers can differ slightly from those of the paper.
- **TTS attacks**: XTTS-v2 samples its output, so a new run gives slightly different
  success rates (within 0.01 in our own rerun).
- **Not included**: the VoxCeleb name-overlap control and the dataset construction
  pipeline need the speakers' names and the source videos, which are not distributed.

Every system trains in seconds on a CPU once the embeddings are cached; only the
embedding extraction, the language and age models and the attacks benefit from a GPU.

## Repository layout

```
protocol/
  pair_annotations.csv   raw country/language strings, same-video flag, family key, per pair code
  negatives.csv.gz       the negatives of the paper (official splits, seeds 0-4)
scripts/
  reproduce_paper.sh     every run of the paper, in order
  tysirai_paper.py       every protocol and trained system through TysirAI, checked against the paper
src/
  prepare_data.py        released dataset -> data/
  pairs_dataset.py       trials and the two protocols
  evaluate.py            EER, confidence intervals, trial files
  extract_embeddings.py  frozen front ends (TysirAI speaker models by default)
  train*.py, sota_tripletnet.py, model.py, losses.py, hyperbolic.py, nullspace.py
                         the paper code of the trained systems (TysirAI recipes reproduce them)
  *_analysis.py, analyses_*.py, *_attack.py, ...
```

## License

The code of this repository is released under the MIT license (`LICENSE`). TysirAI is under
the Apache-2.0 license.

The dataset has its own terms: the annotations, metadata and splits are under CC BY-NC 4.0,
and the audio is available for non-commercial research and teaching under the data use
agreement accepted on the dataset page. The copyright of the audio stays with the owners of
the original videos.

The scripts download pretrained models that keep their own licenses:

| Model | Used for | License |
|---|---|---|
| speechbrain/spkrec-ecapa-voxceleb | ECAPA-TDNN embeddings | Apache-2.0 |
| IDRnD/ReDimNet (b2, vox2, ptn) | ReDimNet embeddings | MIT |
| microsoft/wavlm-base-plus-sv, microsoft/unispeech-sat-base-plus-sv | X-vector embeddings | not stated on the model pages (the UniLM repository is MIT) |
| speechbrain/lang-id-voxlingua107-ecapa | spoken language of each clip | Apache-2.0 |
| audeering/wav2vec2-large-robust-24-ft-age-gender | predicted age | CC BY-NC-SA 4.0 (non-commercial) |
| Coqui FreeVC24 | voice-conversion attack | MIT |
| Coqui XTTS-v2 | TTS-cloning attack | Coqui Public Model License (non-commercial) |
| clovaai/aasist | spoofing countermeasure | MIT |

The non-commercial terms of the age model and of XTTS-v2 apply to anyone who runs those
scripts.

## Citation

The paper citation will be added on publication. Until then, please cite the dataset:

```bibtex
@misc{kinshipvoice2026,
  title        = {{KinshipVoice}: An In-the-Wild, Multilingual Audio Dataset and Family-Disjoint Benchmark for Speaker Kinship Verification},
  author       = {Bekhouche, Salah Eddine and Chergui, Abdelhakim and Bounab, Yazid and Benlamoudi, Azeddine and Dornaika, Fadi and Hadid, Abdenour},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/datasets/Bekhouche/KinshipVoice}}
}
```
