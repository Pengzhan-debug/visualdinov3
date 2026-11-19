#!/usr/bin/env bash
# Cross-domain validation of the decoupled dual branch on extra datasets.
# Same visa clean-control checkpoint (zero-shot CLIP); DINO memory from each
# dataset's own train normals (in-domain memory).
set -u
cd /media/lenovo/sda6/data/pz/visualad_dinov3 || exit 1
PY=/media/lenovo/sda7/conda/envs/visualad/bin/python
export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=experiment/extra_cross_batch1.log

echo "[$(date +%F' '%T)] queue started (mpdd btad sdd)" >>"$LOG"
while true; do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
  if [ "${FREE:-0}" -ge 18000 ]; then
    sleep 60
    FREE2=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ "${FREE2:-0}" -ge 18000 ]; then
      echo "[$(date +%F' '%T)] GPU free ${FREE2}MiB -> start" >>"$LOG"
      break
    fi
  else
    echo "[$(date +%F' '%T)] waiting, GPU free ${FREE}MiB" >>"$LOG"
  fi
  sleep 120
done

CKPT=experiment/train_visa_split_stage3_6/final_model.pth
DATA=/media/lenovo/sda7/pz/data

for DS in mpdd btad sdd; do
  echo "[$(date +%F' '%T)] === $DS legacy ===" >>"$LOG"
  "$PY" -u test.py \
    --test_data_path "$DATA/$DS" --test_dataset "$DS" \
    --checkpoint_path "$CKPT" \
    --save_path "experiment/eval_${DS}_legacy_splitckpt" \
    > "experiment/eval_${DS}_legacy_splitckpt_stdout.log" 2>&1
  echo "[$(date +%F' '%T)] $DS legacy exit $?" >>"$LOG"

  echo "[$(date +%F' '%T)] === $DS decoupled dual ===" >>"$LOG"
  "$PY" -u test.py \
    --test_data_path "$DATA/$DS" --test_dataset "$DS" \
    --checkpoint_path "$CKPT" \
    --save_path "experiment/eval_${DS}_dualdecoup_splitckpt" \
    --dual_branch --dual_branch_decouple_sample \
    --memory_data_path "$DATA/$DS" --memory_dataset "$DS" \
    > "experiment/eval_${DS}_dualdecoup_splitckpt_stdout.log" 2>&1
  echo "[$(date +%F' '%T)] $DS decoupled exit $?" >>"$LOG"
done
echo "[$(date +%F' '%T)] batch1 done" >>"$LOG"
