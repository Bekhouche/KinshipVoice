#!/bin/bash
# Reproduces every result of the paper, in order. Run from the repository root after
#   python src/prepare_data.py --hf-dir <dataset> (or --from-hub)
# Each step writes JSON files to src/results/ and per-trial scores to src/results/trials/.
# CPU is enough for steps 1 to 4 and 7; steps 0, 5 and 6 are much faster on a GPU.
#
# Environment variables:
#   PY        Python with torch, torchaudio, speechbrain, scikit-learn (default: python)
#   PY_TTS    Python with coqui-tts, for the attacks of step 6 (default: $PY)
#   DEVICE    cpu (default, as for the paper) or cuda, for the embedding extraction
#   AASIST_DIR  checkout of github.com/clovaai/aasist with its pretrained weights (step 6)
#   KV_SAVE_AUDIO  where the attack audio is written (step 6); never redistribute it
set -eu
PY=${PY:-python}
PY_TTS=${PY_TTS:-$PY}
DEVICE=${DEVICE:-cpu}
M="--match-demographics --neg-ratio 3"
run() { echo ">>> $*"; "$@"; }

# 0. frozen speaker embeddings (GPU recommended)
for fe in ecapa redimnet wavlm unispeech_sat; do run $PY src/extract_embeddings.py --frontend $fe --device "$DEVICE"; done

# 1. zero-shot scoring and the metadata-only rule (Table III, RQ1)
run $PY src/baseline_eval.py
run $PY src/baseline_eval.py $M
run $PY src/baseline_eval.py $M --exclude-same-video
run $PY src/demographics_baseline.py
run $PY src/mutual_information_analysis.py
run $PY src/stratified_extended.py
for fe in ecapa redimnet; do
  run $PY src/permutation_check.py --frontend $fe
  run $PY src/permutation_check.py --frontend $fe --match-demographics
  run $PY src/stratified_analysis.py --frontend $fe
done

# 2. trained systems under the primary protocol (Table IV)
for fe in ecapa redimnet; do
  run $PY src/sota_tripletnet.py --frontend $fe $M
  run $PY src/train.py --config euclidean_affine --frontend $fe $M
  for ac in reconstruction variance; do run $PY src/sweep.py --frontend $fe --anti-collapse $ac $M; done
  for it in 3 5 10 15 20 25 30; do run $PY src/train_nullspace.py --frontend $fe --iterations $it $M; done
done
# selected points (best validation EER of each sweep), five seeds each
pts="ecapa reconstruction 2.0 2.0
ecapa variance 1.0 1.0
redimnet reconstruction 0.5 0.5
redimnet variance 0.5 0.5"
while read fe ac L W; do
  for s in 1 2 3 4 0; do
    run $PY src/train.py --config full --frontend $fe --anti-collapse $ac --grl-lambda $L --recon-weight $W --seed $s $M
    run $PY src/train.py --config full --frontend $fe --anti-collapse $ac --grl-lambda 0 --recon-weight $W --seed $s $M
  done
done <<< "$pts"
run $PY src/lr_sweep.py --frontend ecapa --anti-collapse reconstruction --grl-lambda 2.0 --recon-weight 2.0 $M
run $PY src/lr_sweep.py --frontend redimnet --anti-collapse variance --grl-lambda 0.5 --recon-weight 0.5 $M
run $PY src/train.py --config disentangle_only --frontend ecapa --anti-collapse reconstruction --grl-lambda 2.0 --recon-weight 2.0 $M
run $PY src/train.py --config disentangle_only --frontend redimnet --anti-collapse reconstruction --grl-lambda 0.5 --recon-weight 0.5 $M
for fe in ecapa redimnet; do run $PY src/train.py --config hyperbolic_only --frontend $fe $M; done
run $PY src/analyze_trials_matched.py
run $PY src/tar_at_far.py
run $PY src/paired_bootstrap.py
run $PY src/family_bootstrap.py $M

# 3. legacy protocol (Supplementary Tables S-legacy)
for fe in ecapa redimnet; do
  for ac in reconstruction variance; do run $PY src/sweep.py --frontend $fe --anti-collapse $ac; done
  run $PY src/train.py --config euclidean_affine --frontend $fe
  run $PY src/sota_tripletnet.py --frontend $fe
  for it in 3 5 10 15 20 25 30; do run $PY src/train_nullspace.py --frontend $fe --iterations $it; done
done
run $PY src/legacy_select.py
run $PY src/analyze_trials_legacy.py

# 4. generalization (languages, splits, regions) and recording conditions
for fe in ecapa redimnet wavlm; do
  for P in "" "$M"; do
    run $PY src/crosslingual_generalization.py --frontend $fe $P
    run $PY src/region_fairness_analysis.py --frontend $fe $P
    run $PY src/region_fairness_analysis.py --frontend $fe --config euclidean_affine $P
    run $PY src/repeated_split_eval.py --frontend $fe --include-affine $P
  done
  run $PY src/region_fairness_matched_resample.py --frontend $fe
done
run $PY src/snr_quartile_analysis.py
run $PY src/snr_quartile_analysis.py $M
run $PY src/audio_diversity_stats.py
run $PY src/excluded_population_eer.py
run $PY src/excluded_population_analysis.py
run $PY src/primary_protocol_feasibility.py

# 5. per-clip spoken language and predicted age (GPU recommended)
run $PY src/clip_language_id.py
run $PY src/clip_age.py

# 6. attacks (GPU; coqui-tts), then the countermeasure
export KV_SAVE_AUDIO="${KV_SAVE_AUDIO:-attack_audio}"
run $PY_TTS src/voice_disguise_attack.py
run $PY_TTS src/voice_disguise_attack.py $M
for job in "voice_cloning_attack.py" "tts_cloning_attack.py" "tts_cloning_attack.py --match-language"; do
  run $PY_TTS src/$job $M --n-pairs 300
done
run $PY src/cm_aasist.py --spoof-dir "$KV_SAVE_AUDIO"

# 7. analyses that combine the outputs above, and the figures
run $PY src/analyses_controls_attacks.py
run $PY src/attack_lang.py
run $PY src/analyses_age_cm_ablation.py
run $PY src/make_figures.py
echo "done"
