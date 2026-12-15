#!/usr/bin/env bash
# Queue: wait for the shared GPU, then run joint stage-3 for every target.
# MVTec-source training runs once for VisA; VisA-source training runs once and
# every other target reuses it through the receipt-checked stage cache.
set -u
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LOG=experiment/zs_joint_stage3_queue.log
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

TARGETS=(visa mvtec btad mpdd dagm dtd sdd brain_mri headct OCT17 clinicdb endo Kvasir)

say "=== Joint stage-3 queue start ==="
nvidia-smi --query-gpu=memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader
df -h /media/lenovo/sda6 | tail -1

for attempt in 1 2 3; do
  wait_gpu 12000
  failed=0
  for dataset in "${TARGETS[@]}"; do
    say "=== joint stage3 attempt $attempt: $dataset ==="
    TARGET_DATASET="$dataset" bash experiment/run_zs_joint_stage3.sh
    rc=$?
    say "=== joint stage3 $dataset rc=$rc (attempt $attempt) ==="
    if [ "$rc" -ne 0 ]; then
      failed=1
    fi
  done
  if [ "$failed" -eq 0 ]; then
    say "=== ALL DONE ==="
    exit 0
  fi
done

say "=== FAILED after retries ==="
exit 1
