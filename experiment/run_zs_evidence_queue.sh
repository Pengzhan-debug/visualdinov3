#!/usr/bin/env bash
# Section 13 evidence queue: source-trained patch/relation heads + region audit.
#   1) train evidence heads on VisA source (dino + clip local control)
#   2) source-val: components, patch/relation/both image scores, clip control
#   3) source-val: region-threshold calibration (plain and pixel 0.5), oracle bound
#   4) select image score and pixel weight on source val
#   5) target MVTec: a1 audit baseline + selected evidence config
set -u
cd /media/lenovo/sda6/data/pz/visualad_dinov3

PY=/media/lenovo/sda7/conda/envs/visualad/bin/python
VIS=/media/lenovo/sda7/pz/data/visa
MVT=/media/lenovo/sda7/pz/data/mvtec
CKPT=experiment/train_visa_split_stage3_6/final_model.pth
MAN=zero_shot/manifests/source.json
OUT=experiment/zs_evidence
ALPHA=0.3
LOG=experiment/zs_evidence_queue.log

mkdir -p "$OUT" experiment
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
    if [ "$waited" -ge 2400 ]; then
      say "GPU still only ${free:-?} MiB free after ${waited}s; proceeding anyway"
      return 0
    fi
    say "GPU free ${free:-?} MiB (< ${need}); waiting 60s"
    sleep 60; waited=$((waited + 60))
  done
}

say "=== Section-13 evidence queue start ==="
nvidia-smi --query-gpu=memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader
wait_gpu 8000

for INPUT in dino clip; do
  say "=== train_evidence ${INPUT} start ==="
  "$PY" -m zero_shot.train_evidence --checkpoint "$CKPT" --source_root "$VIS" \
    --manifest "$MAN" --patch_input "$INPUT" --out "$OUT/$INPUT"
  say "=== train_evidence ${INPUT} rc=$? ==="
done

if [ ! -f "$OUT/dino/evidence.pth" ]; then
  say "FATAL: $OUT/dino/evidence.pth missing; aborting"
  exit 1
fi
EVID="$OUT/dino/evidence.pth"
EVID_CLIP="$OUT/clip/evidence.pth"

SRC=(--checkpoint "$CKPT" --target_root "$VIS" --manifest "$MAN" --split val
     --variant a1 --propagation replace --alpha "$ALPHA" --pro_mode visualad)

run_src() {
  local name=$1; shift
  say "=== source_${name} start ==="
  "$PY" -m zero_shot.eval "${SRC[@]}" --out "$OUT/source_${name}" "$@"
  say "=== source_${name} rc=$? ==="
}

run_src components --evidence_ckpt "$EVID" --score_ablation
run_src patch --evidence_ckpt "$EVID" --image_score evidence --patch_weight 0.25
run_src relation --evidence_ckpt "$EVID" --image_score evidence --relation_weight 0.25
run_src both --evidence_ckpt "$EVID" --image_score evidence --patch_weight 0.25 --relation_weight 0.25
if [ -f "$EVID_CLIP" ]; then
  run_src clip_patch --evidence_ckpt "$EVID_CLIP" --image_score evidence --patch_weight 0.25
fi
run_src calib --calibrate_regions
run_src pixel_calibration --evidence_ckpt "$EVID" --pixel_weight 0.5 --calibrate_regions
run_src oracle_calibration --oracle_boundary --calibrate_regions
run_src oracle --oracle_boundary --region_thresholds "$OUT/source_oracle_calibration/results.json"

IMAGE_SEL=$("$PY" - "$OUT" <<'PYEOF'
import json, os, sys
out = sys.argv[1]
def mean(name):
    return json.load(open(os.path.join(out, name, 'results.json')))['mean']
base = mean('source_components')['smp_ap']
cands = [('z0_topk', base, 0.0, 0.0, 'dino'),
         ('evidence', mean('source_patch')['smp_ap'], 0.25, 0.0, 'dino'),
         ('evidence', mean('source_relation')['smp_ap'], 0.0, 0.25, 'dino'),
         ('evidence', mean('source_both')['smp_ap'], 0.25, 0.25, 'dino')]
if os.path.isdir(os.path.join(out, 'source_clip_patch')):
    cands.append(('evidence', mean('source_clip_patch')['smp_ap'], 0.25, 0.0, 'clip'))
best = max(cands, key=lambda c: c[1])
if best[1] <= base + 1e-9:
    best = cands[0]
for c in cands:
    print('  image %-8s smp_AP %.2f  wp %.2f wr %.2f %s' % (c[0], c[1]*100, c[2], c[3], c[4]), file=sys.stderr)
print('IMG_MODE=%s; WP=%s; WR=%s; HEAD_KIND=%s' % (best[0], best[2], best[3], best[4]))
PYEOF
)
eval "$IMAGE_SEL"
say "selected image: MODE=${IMG_MODE} WP=${WP} WR=${WR} HEAD=${HEAD_KIND}"

PIXEL_CAL=source_pixel_calibration
if [ "$HEAD_KIND" = clip ] && [ -f "$EVID_CLIP" ]; then
  run_src pixel_calibration_clip --evidence_ckpt "$EVID_CLIP" --pixel_weight 0.5 --calibrate_regions
  PIXEL_CAL=source_pixel_calibration_clip
fi

PIXEL_SEL=$("$PY" - "$OUT" "$PIXEL_CAL" <<'PYEOF'
import json, os, sys
out, cal = sys.argv[1], sys.argv[2]
def px(name):
    return json.load(open(os.path.join(out, name, 'results.json')))['mean']['px_ap']
base = px('source_components')
pix = px(cal)
print('  pixel   w0   %.2f  w0.5 %.2f (%s)' % (base*100, pix*100, cal), file=sys.stderr)
if pix > base + 1e-9:
    print('PIXEL_W=0.5; THR=%s' % os.path.join(out, cal, 'results.json'))
else:
    print('PIXEL_W=0; THR=%s' % os.path.join(out, 'source_calib', 'results.json'))
PYEOF
)
eval "$PIXEL_SEL"
say "selected pixel: PIXEL_W=${PIXEL_W} THR=${THR}"

if [ "$HEAD_KIND" = clip ]; then EVID_SEL="$EVID_CLIP"; else EVID_SEL="$EVID"; fi

say "=== mvtec_a1_audit start ==="
"$PY" -m zero_shot.eval --checkpoint "$CKPT" --target_root "$MVT" --variant a1 \
  --propagation replace --alpha "$ALPHA" --pro_mode visualad \
  --region_thresholds "$OUT/source_calib/results.json" --out "$OUT/mvtec_a1_audit"
say "=== mvtec_a1_audit rc=$? ==="

TGT=(--checkpoint "$CKPT" --target_root "$MVT" --variant a1 --propagation replace
     --alpha "$ALPHA" --pro_mode visualad --score_ablation --region_thresholds "$THR")
if [ "$IMG_MODE" = evidence ]; then
  TGT+=(--image_score evidence --patch_weight "$WP" --relation_weight "$WR" --evidence_ckpt "$EVID_SEL")
fi
if [ "$PIXEL_W" != "0" ]; then
  TGT+=(--pixel_weight "$PIXEL_W")
  case " ${TGT[*]} " in
    *" --evidence_ckpt "*) ;;
    *) TGT+=(--evidence_ckpt "$EVID_SEL") ;;
  esac
fi

say "=== mvtec_selected start ==="
"$PY" -m zero_shot.eval "${TGT[@]}" --out "$OUT/mvtec_selected"
say "=== mvtec_selected rc=$? ==="

say "selected: MODE=${IMG_MODE} WP=${WP} WR=${WR} HEAD=${HEAD_KIND} PIXEL_W=${PIXEL_W}"
say "=== ALL DONE ==="
