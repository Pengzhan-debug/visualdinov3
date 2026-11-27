#!/usr/bin/env bash
# Transductive zero-shot probe: test stream as its own DINOv3 normal reference.
# No target-domain normal images, no labels for scoring, no training.
set -u
cd /media/lenovo/sda6/data/pz/visualad_dinov3 || exit 1
PY=/media/lenovo/sda7/conda/envs/visualad/bin/python
export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=experiment/test_bank_probe.log
CKPT=experiment/train_visa_split_stage3_6/final_model.pth
DATA=/media/lenovo/sda7/pz/data

echo "[$(date +%F' '%T)] test-bank probe queued" >>"$LOG"
while true; do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
  if [ "${FREE:-0}" -ge 18000 ]; then
    sleep 30
    FREE2=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ "${FREE2:-0}" -ge 18000 ]; then
      echo "[$(date +%F' '%T)] GPU free ${FREE2}MiB -> start" >>"$LOG"; break
    fi
  fi
  sleep 60
done

echo "[$(date +%F' '%T)] === mvtec ===" >>"$LOG"
"$PY" -u probe_test_bank.py \
  --test_data_path "$DATA/mvtec" --test_dataset mvtec \
  --checkpoint_path "$CKPT" --trims 10 20 --k 3 \
  --save_dir experiment/test_bank_probe/mvtec \
  > experiment/test_bank_probe_mvtec_stdout.log 2>&1
echo "[$(date +%F' '%T)] mvtec exit $?" >>"$LOG"

echo "[$(date +%F' '%T)] === visa_split_eval ===" >>"$LOG"
"$PY" -u probe_test_bank.py \
  --test_data_path "$DATA/visa_split_eval" --test_dataset visa \
  --checkpoint_path "$CKPT" --trims 10 20 --k 3 \
  --save_dir experiment/test_bank_probe/visa_split_eval \
  > experiment/test_bank_probe_visa_stdout.log 2>&1
echo "[$(date +%F' '%T)] visa exit $?" >>"$LOG"
echo "[$(date +%F' '%T)] test-bank probe done" >>"$LOG"
