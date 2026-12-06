#!/usr/bin/env bash
# Section 23 queue: train SAF candidate D on full-model image ranking + small-defect coverage,
# then compare A / C / D on VisA holdout and (if selected) the fixed MVTec split.
set -u
cd /media/lenovo/sda6/data/pz/visualad_dinov3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=/media/lenovo/sda7/conda/envs/visualad/bin/python
VIS=/media/lenovo/sda7/pz/data/visa
TARGET=/media/lenovo/sda7/pz/data/mvtec
CKPT=experiment/train_visa_split_stage3_6/final_model.pth
RUN=experiment/zs_saf_full_model_finetune
LOG=experiment/zs_saf_full_model_finetune.log

mkdir -p "$RUN"
exec > >(tee -a "$LOG") 2>&1

say() { echo "[$(date '+%F %T')] $*"; }

wait_gpu() {
  local need=${1:-12000} waited=0
  while true; do
    local free
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    if [ -n "$free" ] && [ "$free" -ge "$need" ]; then
      say "GPU free ${free} MiB (>= ${need})"
      return 0
    fi
    if [ "$waited" -ge 21600 ]; then
      say "GPU still only ${free:-?} MiB free after ${waited}s; proceeding anyway"
      return 0
    fi
    say "GPU free ${free:-?} MiB (< ${need}); waiting 60s"
    sleep 60; waited=$((waited + 60))
  done
}

say "=== Section-23 SAF full-model finetune queue start ==="
nvidia-smi --query-gpu=memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader
df -h /media/lenovo/sda6 | tail -1

for attempt in 1 2 3 4 5; do
  wait_gpu 12000
  say "=== saf_full_model_finetune attempt $attempt ==="
  "$PY" -m zero_shot.saf_full_model_finetune \
    --checkpoint "$CKPT" \
    --source_root "$VIS" \
    --target_root "$TARGET" \
    --out "$RUN"
  rc=$?
  say "=== saf_full_model_finetune rc=$rc (attempt $attempt) ==="
  if [ "$rc" -eq 0 ]; then
    say "=== ALL DONE ==="
    exit 0
  fi
done

say "=== FAILED after retries ==="
exit 1
