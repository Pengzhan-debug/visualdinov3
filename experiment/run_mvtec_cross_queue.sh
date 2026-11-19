#!/usr/bin/env bash
# Cross-domain validation of the decoupled dual branch:
#   same visa clean-control checkpoint -> MVTec test (zero-shot CLIP, in-domain DINO memory)
#   1) legacy path, 2) decoupled dual branch
set -u
cd /media/lenovo/sda6/data/pz/visualad_dinov3 || exit 1
PY=/media/lenovo/sda7/conda/envs/visualad/bin/python
export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=experiment/mvtec_cross_queue.log

echo "[$(date +%F' '%T)] queue started" >>"$LOG"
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
MVTEC=/media/lenovo/sda7/pz/data/mvtec

"$PY" -u test.py \
  --test_data_path "$MVTEC" --test_dataset mvtec \
  --checkpoint_path "$CKPT" \
  --save_path experiment/eval_mvtec_legacy_splitckpt \
  > experiment/eval_mvtec_legacy_splitckpt_stdout.log 2>&1
echo "[$(date +%F' '%T)] legacy eval exit $?" >>"$LOG"

"$PY" -u test.py \
  --test_data_path "$MVTEC" --test_dataset mvtec \
  --checkpoint_path "$CKPT" \
  --save_path experiment/eval_mvtec_dualdecoup_splitckpt \
  --dual_branch --dual_branch_decouple_sample \
  --memory_data_path "$MVTEC" --memory_dataset mvtec \
  > experiment/eval_mvtec_dualdecoup_splitckpt_stdout.log 2>&1
echo "[$(date +%F' '%T)] decoupled dual eval exit $?" >>"$LOG"
echo "[$(date +%F' '%T)] done" >>"$LOG"
