#!/usr/bin/env bash
# Wait for the shared GPU, then use the same V2-F defaults as the batch runner.
set -u
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LOG=experiment/zs_joint_stage3_v2_dual_queue.log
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

say "=== Joint stage-3 queue: ${STUDIES:-v2_dual} ==="
if [[ ${1:-} != --prepare_only ]]; then wait_gpu 12000; fi
exec bash experiment/run_zs_joint_stage3_v2.sh "$@"
