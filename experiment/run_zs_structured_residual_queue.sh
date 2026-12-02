#!/usr/bin/env bash
# Section 16 queue: structural relation negatives + source-selected positive-residual gate.
#   1) relation holdout: 4x4 random-token negatives vs 4x4 structured image negatives
#   2) cross-domain pass 1: official / deployed / selected relation head
#   3) source-val gate sweep lambda 0 / 0.25 / 0.50
#   4) cross-domain pass 2: adds the source-selected gate (earlier results reused)
set -u
cd /media/lenovo/sda6/data/pz/visualad_dinov3

PY=/media/lenovo/sda7/conda/envs/visualad/bin/python
VIS=/media/lenovo/sda7/pz/data/visa
MVT=/media/lenovo/sda7/pz/data/mvtec
CKPT=experiment/train_visa_split_stage3_6/final_model.pth
HEAD=experiment/zs_evidence/dino/evidence.pth
OFFICIAL=/media/lenovo/sda6/data/pz/VisualAD-twostage-adapter/experiments/final_clip/train_visa/checkpoints/final_model.pth
MAN=zero_shot/manifests/source.json
RUN=experiment/zs_structured_residual
LOG=experiment/zs_structured_residual_queue.log

mkdir -p "$RUN"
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

say "=== Section-16 structured-residual queue start ==="
nvidia-smi --query-gpu=memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader
wait_gpu 8000

say "=== train_relation (structured negatives) start ==="
"$PY" -m zero_shot.train_relation --evidence_ckpt "$HEAD" --source_root "$VIS" \
  --manifest "$MAN" --holdout_classes capsules macaroni2 pcb2 --structured_negatives \
  --out "$RUN/relation"
say "=== train_relation rc=$? ==="

REL=()
if [ -f "$RUN/relation/selection.json" ]; then
  REL=(--relation_selection "$RUN/relation/selection.json")
else
  say "WARN: relation selection missing; using deployed relation head"
fi

say "=== cross_domain pass 1 start ==="
"$PY" -m zero_shot.cross_domain --official_checkpoint "$OFFICIAL" --checkpoint "$CKPT" \
  --evidence_ckpt "$HEAD" --target_root "$MVT" --out "$RUN/mvtec" "${REL[@]}"
say "=== cross_domain pass 1 rc=$? ==="

PIX=()
if "$PY" -m zero_shot.gate_sweep --checkpoint "$CKPT" --evidence_ckpt "$HEAD" \
  --source_root "$VIS" --source_manifest "$MAN" --out "$RUN/pixel"; then
  PIX=(--pixel_selection "$RUN/pixel/selection.json")
else
  say "WARN: gate sweep failed; skipping gated cross-domain pass"
fi

say "=== cross_domain pass 2 start ==="
"$PY" -m zero_shot.cross_domain --official_checkpoint "$OFFICIAL" --checkpoint "$CKPT" \
  --evidence_ckpt "$HEAD" --target_root "$MVT" --out "$RUN/mvtec" "${REL[@]}" "${PIX[@]}"
say "=== cross_domain pass 2 rc=$? ==="

say "=== ALL DONE ==="
