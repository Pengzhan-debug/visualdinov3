#!/usr/bin/env bash
# End-to-end strict zero-shot evaluation via test.py --dual_branch_mode zero:
# pixel map = dense DINOv3 leave-one-image-out bank over the test stream,
# image level = the existing MuSc-style chain (patch rarity + RsCIN).
# No target-domain normal images, no labels, no training.
set -u
cd /media/lenovo/sda6/data/pz/visualad_dinov3 || exit 1
PY=/media/lenovo/sda7/conda/envs/visualad/bin/python
export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=experiment/zero_mode_eval.log
CKPT=experiment/train_visa_split_stage3_6/final_model.pth
DATA=/media/lenovo/sda7/pz/data

echo "[$(date +%F' '%T)] zero-mode eval queued" >>"$LOG"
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
  echo "[$(date +%F' '%T)] === $DIR zero mode ===" >>"$LOG"
  "$PY" -u test.py \
    --test_data_path "$DATA/$DIR" --test_dataset "$NAME" \
    --checkpoint_path "$CKPT" \
    --save_path "experiment/eval_${DIR}_zeromode" \
    --dual_branch --dual_branch_mode zero --dual_branch_decouple_sample \
    --zero_k 3 --zero_degrees 1 --zero_fuse_w 0.0 \
    > "experiment/eval_${DIR}_zeromode_stdout.log" 2>&1
  echo "[$(date +%F' '%T)] $DIR exit $?" >>"$LOG"
done
echo "[$(date +%F' '%T)] zero-mode eval done" >>"$LOG"
