#!/usr/bin/env bash
# Wait for the shared GPU to free up, then run the clean visa in-domain control:
#   train on visa_split_train -> eval on visa_split_eval (legacy + dual branch).
set -u
cd /media/lenovo/sda6/data/pz/visualad_dinov3 || exit 1
PY=/media/lenovo/sda7/conda/envs/visualad/bin/python
export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=experiment/visa_split_queue.log

echo "[$(date +%F' '%T)] queue started" >>"$LOG"
while true; do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
  if [ "${FREE:-0}" -ge 18000 ]; then
    # require the condition to hold twice, 60s apart, to avoid grabbing mid-allocation
    sleep 60
    FREE2=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ "${FREE2:-0}" -ge 18000 ]; then
      echo "[$(date +%F' '%T)] GPU free ${FREE2}MiB -> start training" >>"$LOG"
      break
    fi
  else
    echo "[$(date +%F' '%T)] waiting, GPU free ${FREE}MiB" >>"$LOG"
  fi
  sleep 180
done

"$PY" -u train_twostagetrain.py \
  --train_data_path /media/lenovo/sda7/pz/data/visa_split_train \
  --train_dataset visa \
  --save_path /media/lenovo/sda6/data/pz/visualad_dinov3/experiment/train_visa_split_stage3_6 \
  > experiment/train_visa_split_stdout.log 2>&1
TRAIN_RC=$?
echo "[$(date +%F' '%T)] training exit ${TRAIN_RC}" >>"$LOG"
[ "$TRAIN_RC" -ne 0 ] && exit 1

CKPT=experiment/train_visa_split_stage3_6/final_model.pth
SPLIT=/media/lenovo/sda7/pz/data/visa_split_eval

"$PY" -u test.py \
  --test_data_path "$SPLIT" --test_dataset visa \
  --checkpoint_path "$CKPT" \
  --save_path experiment/eval_visa_split_dual \
  --dual_branch --memory_data_path "$SPLIT" --memory_dataset visa \
  > experiment/eval_visa_split_dual_stdout.log 2>&1
echo "[$(date +%F' '%T)] dual eval exit $?" >>"$LOG"

"$PY" -u test.py \
  --test_data_path "$SPLIT" --test_dataset visa \
  --checkpoint_path "$CKPT" \
  --save_path experiment/eval_visa_split_legacy \
  > experiment/eval_visa_split_legacy_stdout.log 2>&1
echo "[$(date +%F' '%T)] legacy eval exit $?" >>"$LOG"
echo "[$(date +%F' '%T)] done" >>"$LOG"
