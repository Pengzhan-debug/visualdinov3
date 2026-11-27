#!/usr/bin/env bash
# v2 of the test-stream bank probe: adds MuSc-style k=1, LNAMD multi-degree
# pooling (1/3/5) and a gentle 3% defect trim; fuses the bank with CLIP at
# w=0.5 / w=0.75 / agreement gate.
set -u
cd /media/lenovo/sda6/data/pz/visualad_dinov3 || exit 1
PY=/media/lenovo/sda7/conda/envs/visualad/bin/python
export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=experiment/test_bank_probe_v2.log
CKPT=experiment/train_visa_split_stage3_6/final_model.pth
DATA=/media/lenovo/sda7/pz/data

echo "[$(date +%F' '%T)] test-bank v2 queued" >>"$LOG"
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

for PAIR in "mvtec:mvtec" "visa_split_eval:visa"; do
  DIR=${PAIR%%:*}; NAME=${PAIR##*:}
  echo "[$(date +%F' '%T)] === $DIR ===" >>"$LOG"
  "$PY" -u probe_test_bank.py \
    --test_data_path "$DATA/$DIR" --test_dataset "$NAME" \
    --checkpoint_path "$CKPT" --trims 3 --k 3 --bank_k1 --degrees 1 3 5 \
    --save_dir "experiment/test_bank_probe_v2/$DIR" \
    > "experiment/test_bank_probe_v2_${DIR}_stdout.log" 2>&1
  echo "[$(date +%F' '%T)] $DIR exit $?" >>"$LOG"
done
echo "[$(date +%F' '%T)] test-bank v2 done" >>"$LOG"
