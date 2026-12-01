#!/usr/bin/env bash
# Section 15 queue: official VisualAD control + multi-scale relation ablation.
#   1) source holdout-class ablation 4x4 vs 4x4+8x8 relation heads
#   2) source matched-FPR pixel diagnostics (deployed config)
#   3) unified MVTec comparison: official, deployed, selected multiscale
set -u
cd /media/lenovo/sda6/data/pz/visualad_dinov3

PY=/media/lenovo/sda7/conda/envs/visualad/bin/python
VIS=/media/lenovo/sda7/pz/data/visa
MVT=/media/lenovo/sda7/pz/data/mvtec
CKPT=experiment/train_visa_split_stage3_6/final_model.pth
HEAD=experiment/zs_evidence/dino/evidence.pth
OFFICIAL=/media/lenovo/sda6/data/pz/VisualAD-twostage-adapter/experiments/final_clip/train_visa/checkpoints/final_model.pth
MAN=zero_shot/manifests/source.json
OUT=experiment/zs_cross_domain
LOG=experiment/zs_cross_domain_queue.log

mkdir -p "$OUT"
exec > >(tee -a "$LOG") 2>&1

say() { echo "[$(date '+%F %T')] $*"; }

wait_gpu() {
  local need=${1:-8000} waited=0
  while true; do
    local free
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ -n "$free" ] && [ "$free" -ge "$need" ]; then
      say "GPU free ${free} MiB (>= ${need})"
      return 0
    fi
    if [ "$waited" -ge 7200 ]; then
      say "GPU still only ${free:-?} MiB free after ${waited}s; proceeding anyway"
      return 0
    fi
    say "GPU free ${free:-?} MiB (< ${need}); waiting 60s"
    sleep 60; waited=$((waited + 60))
  done
}

say "=== Section-15 cross-domain queue start ==="
nvidia-smi --query-gpu=memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader
wait_gpu 8000

say "=== train_relation start ==="
"$PY" -m zero_shot.train_relation --evidence_ckpt "$HEAD" --source_root "$VIS" \
  --manifest "$MAN" --holdout_classes capsules macaroni2 pcb2 --out "$OUT/relation"
say "=== train_relation rc=$? ==="

say "=== source_pixel_diagnostics start ==="
"$PY" -m zero_shot.eval --checkpoint "$CKPT" --evidence_ckpt "$HEAD" \
  --target_root "$VIS" --manifest "$MAN" --split val --variant a1 --pro_mode visualad \
  --pixel_weight 0.50 --matched_fpr 0.01 0.04 --out "$OUT/source_pixel_diagnostics"
say "=== source_pixel_diagnostics rc=$? ==="

REL=()
if [ -f "$OUT/relation/selection.json" ]; then
  REL=(--relation_selection "$OUT/relation/selection.json")
else
  say "WARN: relation selection missing; running official vs deployed only"
fi

say "=== cross_domain start ==="
"$PY" -m zero_shot.cross_domain --official_checkpoint "$OFFICIAL" --checkpoint "$CKPT" \
  --evidence_ckpt "$HEAD" --target_root "$MVT" --out "$OUT/mvtec" "${REL[@]}"
say "=== cross_domain rc=$? ==="

say "=== ALL DONE ==="
