#!/usr/bin/env bash
# Section 19 queue: structural map head on DINO layers 12+18 vs the 18+24 reference.
#   1) structure_study --layers 12 18 (train, VisA selection, MVTec acceptance)
#   2) layer comparison against experiment/zs_structural_map
set -u
cd /media/lenovo/sda6/data/pz/visualad_dinov3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=/media/lenovo/sda7/conda/envs/visualad/bin/python
VIS=/media/lenovo/sda7/pz/data/visa
TARGET=/media/lenovo/sda7/pz/data/mvtec
CKPT=experiment/train_visa_split_stage3_6/final_model.pth
MAN=zero_shot/manifests/source.json
PREV=experiment/zs_structured_residual
REF=experiment/zs_structural_map
RUN=experiment/zs_structural_map_12_18
LOG=experiment/zs_structural_map_12_18_queue.log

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

say "=== Section-19 structural-map 12+18 queue start ==="
nvidia-smi --query-gpu=memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader

for attempt in 1 2 3 4 5; do
  wait_gpu 12000
  say "=== structure_study 12+18 attempt $attempt ==="
  "$PY" -m zero_shot.structure_study \
    --checkpoint "$CKPT" --relation_selection "$PREV/relation/selection.json" \
    --source_root "$VIS" --source_manifest "$MAN" --source_out "$RUN/source" \
    --target_root "$TARGET" --target_manifest "$PREV/mvtec/target_manifest.json" \
    --target_baseline experiment/zs_window_relation/mvtec/baseline \
    --layers 12 18 --out "$RUN/mvtec"
  rc=$?
  say "=== structure_study 12+18 rc=$rc (attempt $attempt) ==="
  if [ "$rc" -eq 0 ]; then
    break
  fi
done

if [ "${rc:-1}" -ne 0 ]; then
  say "structure_study failed after retries; aborting"
  exit 1
fi

say "=== compare_structural_layers start ==="
"$PY" -m zero_shot.compare_structural_layers --reference "$REF" --candidate "$RUN"
say "=== compare_structural_layers rc=$? ==="

say "=== ALL DONE ==="
