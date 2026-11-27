#!/usr/bin/env bash
# Medical datasets cross-domain.
# 3a: all-lesion segmentation sets (no normal images -> legacy pixel metrics only,
#     dual branch N/A): clinicdb, endo, Kvasir, isic(ISBI), tn3k(thyroid).
# 3b: brain_mri held-out-normal split -> sample-level legacy vs decoupled dual.
set -u
cd /media/lenovo/sda6/data/pz/visualad_dinov3 || exit 1
PY=/media/lenovo/sda7/conda/envs/visualad/bin/python
export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=experiment/medical_batch3.log

echo "[$(date +%F' '%T)] queue started (medical)" >>"$LOG"
while true; do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
  if [ "${FREE:-0}" -ge 18000 ]; then
    sleep 60
    FREE2=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ "${FREE2:-0}" -ge 18000 ]; then
      echo "[$(date +%F' '%T)] GPU free ${FREE2}MiB -> start" >>"$LOG"; break
    fi
  else
    echo "[$(date +%F' '%T)] waiting, GPU free ${FREE}MiB" >>"$LOG"
  fi
  sleep 120
done

CKPT=experiment/train_visa_split_stage3_6/final_model.pth
DATA=/media/lenovo/sda7/pz/data

# --- 3a: lesion segmentation sets (legacy, pixel-level only) ---
for PAIR in "clinicdb:clinicdb" "endo:endo" "Kvasir:Kvasir" "isic:ISBI" "tn3k:thyroid"; do
  DIR=${PAIR%%:*}; NAME=${PAIR##*:}
  echo "[$(date +%F' '%T)] === $DIR legacy (--test_dataset $NAME) ===" >>"$LOG"
  "$PY" -u test.py \
    --test_data_path "$DATA/$DIR" --test_dataset "$NAME" \
    --checkpoint_path "$CKPT" \
    --save_path "experiment/eval_${DIR}_legacy_splitckpt" \
    > "experiment/eval_${DIR}_legacy_splitckpt_stdout.log" 2>&1
  echo "[$(date +%F' '%T)] $DIR legacy exit $?" >>"$LOG"
done

# --- 3b: brain_mri held-out normal split (sample-level only) ---
echo "[$(date +%F' '%T)] === brain_mri_split legacy ===" >>"$LOG"
"$PY" -u test.py \
  --test_data_path "$DATA/brain_mri_split" --test_dataset brain_mri \
  --checkpoint_path "$CKPT" \
  --save_path experiment/eval_brainmri_legacy_splitckpt \
  > experiment/eval_brainmri_legacy_splitckpt_stdout.log 2>&1
echo "[$(date +%F' '%T)] brain_mri legacy exit $?" >>"$LOG"

echo "[$(date +%F' '%T)] === brain_mri_split decoupled dual ===" >>"$LOG"
"$PY" -u test.py \
  --test_data_path "$DATA/brain_mri_split" --test_dataset brain_mri \
  --checkpoint_path "$CKPT" \
  --save_path experiment/eval_brainmri_dualdecoup_splitckpt \
  --dual_branch --dual_branch_decouple_sample \
  --memory_data_path "$DATA/brain_mri_split" --memory_dataset brain_mri \
  > experiment/eval_brainmri_dualdecoup_splitckpt_stdout.log 2>&1
echo "[$(date +%F' '%T)] brain_mri dual exit $?" >>"$LOG"
echo "[$(date +%F' '%T)] medical batch done" >>"$LOG"
