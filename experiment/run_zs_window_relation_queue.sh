#!/usr/bin/env bash
# Section 17 queue: overlapping corner windows + same-fold relation fusion.
#   1) --window_only: source window calibration, beta selection, MVTec pixel stage
#   2) full run: reuse pass-1 results, add relation alpha selection and combined target report
set -u
cd /media/lenovo/sda6/data/pz/visualad_dinov3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=/media/lenovo/sda7/conda/envs/visualad/bin/python
VIS=/media/lenovo/sda7/pz/data/visa
TARGET=/media/lenovo/sda7/pz/data/mvtec
CKPT=experiment/train_visa_split_stage3_6/final_model.pth
MAN=zero_shot/manifests/source.json
PREV=experiment/zs_structured_residual
RUN=experiment/zs_window_relation
LOG=experiment/zs_window_relation_queue.log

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

# Retry a step across GPU contention; completed evals are reused on the next attempt.
run_step() {
  local name=$1; shift
  local attempt
  for attempt in 1 2 3 4 5; do
    wait_gpu 12000
    say "=== $name attempt $attempt ==="
    "$@"
    local rc=$?
    if [ "$rc" -eq 0 ]; then
      say "=== $name rc=0 ==="
      return 0
    fi
    say "=== $name rc=$rc (attempt $attempt) ==="
    if [ "$attempt" -eq 5 ]; then
      return "$rc"
    fi
    say "retrying $name after GPU wait"
  done
}

ARGS=(--checkpoint "$CKPT" --relation_selection "$PREV/relation/selection.json"
      --source_root "$VIS" --source_manifest "$MAN" --source_out "$RUN/source"
      --target_root "$TARGET" --target_manifest "$PREV/mvtec/target_manifest.json"
      --out "$RUN/mvtec")

say "=== Section-17 window/relation queue start ==="
nvidia-smi --query-gpu=memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader

if ! run_step "iterate --window_only" "$PY" -m zero_shot.iterate "${ARGS[@]}" --window_only; then
  say "window stage failed after retries; aborting"
  exit 1
fi

if ! run_step "iterate full" "$PY" -m zero_shot.iterate "${ARGS[@]}"; then
  say "full stage failed after retries; aborting"
  exit 1
fi

say "=== ALL DONE ==="
