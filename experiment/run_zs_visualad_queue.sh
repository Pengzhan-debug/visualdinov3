#!/usr/bin/env bash
# VisualAD-aligned bank-free ablations.
#   1) source-val a0 baseline
#   2) source-val a1 x {replace,resample,spatial,residual} + score ablation
#   3) pick propagation by source px_AP
#   4) fit image heads (regional/joint) on source train
#   5) source-val image-score check, pick regional vs joint
#   6) target MVTec: a0 + a1(default) + a1(regional) + a1(joint)
set -u
cd /media/lenovo/sda6/data/pz/visualad_dinov3

PY=/media/lenovo/sda7/conda/envs/visualad/bin/python
VIS=/media/lenovo/sda7/pz/data/visa
MVT=/media/lenovo/sda7/pz/data/mvtec
CKPT=experiment/train_visa_split_stage3_6/final_model.pth
MAN=zero_shot/manifests/source.json
OUT=experiment/zs_visualad
ALPHA=0.3
LOG=experiment/zs_visualad_queue.log

mkdir -p "$OUT" experiment
exec > >(tee -a "$LOG") 2>&1

say() { echo "[$(date '+%F %T')] $*"; }

wait_gpu() {
  local need=${1:-6500} waited=0
  while true; do
    local free
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ -n "$free" ] && [ "$free" -ge "$need" ]; then
      say "GPU free ${free} MiB (>= ${need})"
      return 0
    fi
    if [ "$waited" -ge 2400 ]; then
      say "GPU still only ${free:-?} MiB free after ${waited}s; proceeding anyway"
      return 0
    fi
    say "GPU free ${free:-?} MiB (< ${need}); waiting 60s"
    sleep 60; waited=$((waited + 60))
  done
}

say "=== VisualAD-aligned queue start ==="
nvidia-smi --query-gpu=memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader
wait_gpu 6500

run_src() {
  local name=$1; shift
  say "=== source_${name} start ==="
  "$PY" -m zero_shot.eval --checkpoint "$CKPT" --target_root "$VIS" \
    --manifest "$MAN" --split val --pro_mode visualad --out "$OUT/source_${name}" "$@"
  say "=== source_${name} rc=$? ==="
}

run_src a0 --variant a0

for PROP in replace resample spatial residual; do
  run_src "$PROP" --variant a1 --propagation "$PROP" --score_ablation
done

PROP=$("$PY" -c "
import json, sys
modes = ['replace', 'resample', 'spatial', 'residual']
best = None
for m in modes:
    r = json.load(open('$OUT/source_%s/results.json' % m))['mean']
    key = (r['px_ap'], r['px_auroc'])
    print('  %-9s px_AP %.2f  px_AUROC %.2f' % (m, r['px_ap']*100, r['px_auroc']*100), file=sys.stderr)
    if best is None or key > best[1]:
        best = (m, key)
print(best[0])
")
say "selected propagation = ${PROP}"

say "=== train_image_head start ==="
"$PY" -m zero_shot.train_image_head --checkpoint "$CKPT" --source_root "$VIS" \
  --manifest "$MAN" --propagation "$PROP" --alpha "$ALPHA" --max_train 2000 \
  --out "$OUT/image_head"
say "=== train_image_head rc=$? ==="
HEAD="$OUT/image_head/image_head.json"

say "=== source_image_scores start ==="
"$PY" -m zero_shot.eval --checkpoint "$CKPT" --target_root "$VIS" \
  --manifest "$MAN" --split val --variant a1 --propagation "$PROP" --alpha "$ALPHA" \
  --image_head "$HEAD" --image_score z0_topk --score_ablation --pro_mode visualad \
  --out "$OUT/source_image_scores"
say "=== source_image_scores rc=$? ==="

SCORE=$("$PY" -c "
import json, sys
a = json.load(open('$OUT/source_image_scores/results.json'))['image_score_ablation']
cand = {k: a[k]['ap'] for k in ('regional', 'joint') if k in a}
print('  image-score AP: ' + ', '.join('%s %.3f' % (k, v) for k, v in cand.items()), file=sys.stderr)
print(max(cand, key=cand.get))
")
say "selected image score = ${SCORE}"

run_tgt() {
  local name=$1; shift
  say "=== mvtec_${name} start ==="
  "$PY" -m zero_shot.eval --checkpoint "$CKPT" --target_root "$MVT" \
    --pro_mode visualad --out "$OUT/mvtec_${name}" "$@"
  say "=== mvtec_${name} rc=$? ==="
}

run_tgt a0 --variant a0
run_tgt "a1_${PROP}" --variant a1 --propagation "$PROP" --alpha "$ALPHA"
for S in regional joint; do
  run_tgt "a1_${PROP}_${S}" --variant a1 --propagation "$PROP" --alpha "$ALPHA" \
    --image_head "$HEAD" --image_score "$S"
done

say "selected: PROP=${PROP} ALPHA=${ALPHA} SCORE=${SCORE}"
say "=== ALL DONE ==="
