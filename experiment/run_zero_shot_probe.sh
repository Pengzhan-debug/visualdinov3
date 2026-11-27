#!/usr/bin/env bash
# Pure zero-shot dual-branch probe (no target-domain normal images).
#  1) smoke: mvtec/bottle, 8 images
#  2) full:  mvtec (visa split ckpt, zero-shot CLIP + reference-free DINOv3)
#  3) full:  visa_split_eval (held-out half)
set -u
cd /media/lenovo/sda6/data/pz/visualad_dinov3 || exit 1
PY=/media/lenovo/sda7/conda/envs/visualad/bin/python
export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=experiment/zero_shot_probe.log
CKPT=experiment/train_visa_split_stage3_6/final_model.pth
DATA=/media/lenovo/sda7/pz/data
# gram_profile / feat_norm inverted on MVTec (lower score = more anomalous);
# gram_lowrank costs 4 SVDs/img/layer but is no better than self_knn -- all dropped.
METHODS="self_knn rarity local_smooth"

echo "[$(date +%F' '%T)] zero-shot probe queued" >>"$LOG"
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

# --- smoke ---
echo "[$(date +%F' '%T)] === smoke mvtec/bottle ===" >>"$LOG"
"$PY" -u evaluate_zero_shot_probe.py \
  --test_data_path "$DATA/mvtec" --test_dataset mvtec \
  --checkpoint_path "$CKPT" --classes bottle --limit_per_class 8 \
  --methods $METHODS \
  --save_dir experiment/zero_shot_probe/smoke_bottle \
  > experiment/zero_shot_probe_smoke_stdout.log 2>&1
echo "[$(date +%F' '%T)] smoke exit $?" >>"$LOG"
if ! grep -q "Saved .*results.json" experiment/zero_shot_probe_smoke_stdout.log; then
  echo "[$(date +%F' '%T)] smoke failed -> abort" >>"$LOG"; exit 1
fi

# --- full mvtec (cross-domain zero-shot) ---
echo "[$(date +%F' '%T)] === full mvtec ===" >>"$LOG"
"$PY" -u evaluate_zero_shot_probe.py \
  --test_data_path "$DATA/mvtec" --test_dataset mvtec \
  --checkpoint_path "$CKPT" --methods $METHODS \
  --save_dir experiment/zero_shot_probe/mvtec \
  > experiment/zero_shot_probe_mvtec_stdout.log 2>&1
echo "[$(date +%F' '%T)] mvtec exit $?" >>"$LOG"

# --- full visa held-out (clean in-domain) ---
echo "[$(date +%F' '%T)] === full visa_split_eval ===" >>"$LOG"
"$PY" -u evaluate_zero_shot_probe.py \
  --test_data_path "$DATA/visa_split_eval" --test_dataset visa \
  --checkpoint_path "$CKPT" --methods $METHODS \
  --save_dir experiment/zero_shot_probe/visa_split_eval \
  > experiment/zero_shot_probe_visa_stdout.log 2>&1
echo "[$(date +%F' '%T)] visa exit $?" >>"$LOG"
echo "[$(date +%F' '%T)] zero-shot probe done" >>"$LOG"
