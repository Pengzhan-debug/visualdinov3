#!/usr/bin/env bash
# Section 21 queue: SAF prototype-margin training on real hard patches vs equal-budget control.
#   1) saf_boundary_study --objective prototype_margin (train, VisA selection, MVTec acceptance)
set -u
cd /media/lenovo/sda6/data/pz/visualad_dinov3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=/media/lenovo/sda7/conda/envs/visualad/bin/python
VIS=/media/lenovo/sda7/pz/data/visa
TARGET=/media/lenovo/sda7/pz/data/mvtec
CKPT=experiment/train_visa_split_stage3_6/final_model.pth
MAN=zero_shot/manifests/source.json
PREV=experiment/zs_structured_residual
RUN=experiment/zs_saf_prototype_margin
LOG=experiment/zs_saf_prototype_margin_queue.log

mkdir -p "$RUN"
exec > >(tee -a "$LOG") 2>&1

say() { echo "[$(date '+%F %T')] $*"; }

wait_gpu() {
  local need=${1:-12000} waited=0
  while true; do
    local free
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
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

say "=== Section-21 SAF prototype-margin queue start ==="
nvidia-smi --query-gpu=memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader

for attempt in 1 2 3 4 5; do
  wait_gpu 12000
  say "=== saf prototype_margin study attempt $attempt ==="
  "$PY" -m zero_shot.saf_boundary_study \
    --objective prototype_margin \
    --checkpoint "$CKPT" \
    --source_root "$VIS" --source_manifest "$MAN" \
    --target_root "$TARGET" \
    --target_manifest "$PREV/mvtec/target_manifest.json" \
    --out "$RUN"
  rc=$?
  say "=== saf prototype_margin study rc=$rc (attempt $attempt) ==="
  if [ "$rc" -eq 0 ]; then
    say "=== ALL DONE ==="
    exit 0
  fi
done

say "=== FAILED after retries ==="
exit 1
