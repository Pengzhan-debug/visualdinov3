#!/usr/bin/env bash
# Queue: wait for the shared GPU, then run the V2 warmup-calibration study.
set -u
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LOG=experiment/zs_joint_stage3_v2_warmup_queue.log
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

say "=== Joint stage-3 V2 warmup-calibration queue start ==="
nvidia-smi --query-gpu=memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader
df -h /media/lenovo/sda6 | tail -1

for attempt in 1 2 3; do
  wait_gpu 12000
  say "=== v2_warmup attempt $attempt ==="
  STUDIES=v2_warmup bash experiment/run_zs_joint_stage3_v2.sh
  rc=$?
  say "=== v2_warmup rc=$rc (attempt $attempt) ==="
  if [ "$rc" -eq 0 ]; then
    say "=== ALL DONE ==="
    exit 0
  fi
done

say "=== FAILED after retries ==="
exit 1
