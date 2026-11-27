#!/usr/bin/env bash
# MVTec zero-mode eval, VisA-trained / MVTec-tested (the protocol we want).
# Uses the v2-probe best cross-domain config: multi-degree (1,3,5) + CLIP fuse w=0.5.
# Runs twice: split-VisA checkpoint (current) and full-VisA baseline checkpoint.
set -u
cd /media/lenovo/sda6/data/pz/visualad_dinov3 || exit 1
PY=/media/lenovo/sda7/conda/envs/visualad/bin/python
export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=experiment/zero_mode_mvtec_fus.log
DATA=/media/lenovo/sda7/pz/data/mvtec

echo "[$(date +%F' '%T)] mvtec zero-mode fusion eval queued" >>"$LOG"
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

for PAIR in \
  "split:experiment/train_visa_split_stage3_6/final_model.pth:eval_mvtec_zeromode_fus" \
  "full:experiment/train_visa_stage3_6/final_model.pth:eval_mvtec_zeromode_fus_fullckpt"; do
  TAG=${PAIR%%:*}; REST=${PAIR#*:}; CKPT=${REST%%:*}; OUT=${REST##*:}
  echo "[$(date +%F' '%T)] === mvtec zero mode ($TAG ckpt) ===" >>"$LOG"
  "$PY" -u test.py \
    --test_data_path "$DATA" --test_dataset mvtec \
    --checkpoint_path "$CKPT" \
    --save_path "experiment/$OUT" \
    --dual_branch --dual_branch_mode zero --dual_branch_decouple_sample \
    --zero_k 3 --zero_degrees 1 3 5 --zero_fuse_w 0.5 \
    > "experiment/${OUT}_stdout.log" 2>&1
  echo "[$(date +%F' '%T)] $TAG exit $?" >>"$LOG"
done
echo "[$(date +%F' '%T)] mvtec zero-mode fusion eval done" >>"$LOG"
