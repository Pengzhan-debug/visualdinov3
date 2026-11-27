#!/usr/bin/env bash
# Zero-mode (no target normals) cross-domain eval with the FULL-VisA checkpoint.
# Standing config: dense test-stream bank, k=3, degrees 1/3/5, CLIP fuse w=0.5.
#
# Usage:
#   experiment/run_zeromode_fullckpt_all.sh                # default: mvtec mpdd btad sdd dagm dtd
#   experiment/run_zeromode_fullckpt_all.sh mvtec btad     # subset
#   experiment/run_zeromode_fullckpt_all.sh clinicdb endo  # medical (see caveat below)
#
# Caveat: clinicdb/endo/Kvasir/isic/tn3k have ZERO normal images in their test
# split, so the leave-one-image-out bank is built from anomalies only and the
# "test stream is mostly normal" assumption breaks. Numbers are indicative only.
set -u
cd /media/lenovo/sda6/data/pz/visualad_dinov3 || exit 1
PY=/media/lenovo/sda7/conda/envs/visualad/bin/python
export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=experiment/zeromode_fullckpt_all.log
DATA_ROOT=/media/lenovo/sda7/pz/data
CKPT=experiment/train_visa_stage3_6/final_model.pth

# directory name -> --test_dataset code used by dataset.py generate_class_info
declare -A CODE=(
  [mvtec]=mvtec [visa]=visa [mpdd]=mpdd [btad]=btad [sdd]=sdd [dagm]=dagm [dtd]=dtd
  [brain_mri]=brain_mri [brain_mri_split]=brain_mri [br35h]=br35h
  [clinicdb]=clinicdb [endo]=endo [Kvasir]=Kvasir [isic]=ISBI [tn3k]=thyroid
  [covid_19]=covid [colondb]=colondb [headct]=headct [OCT17]=OCT17
)

DATASETS=("$@")
if [ ${#DATASETS[@]} -eq 0 ]; then
  DATASETS=(mvtec mpdd btad sdd dagm dtd)
fi

echo "[$(date +%F' '%T)] zero-mode fullckpt eval queued: ${DATASETS[*]}" >>"$LOG"
while true; do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
  if [ "${FREE:-0}" -ge 18000 ]; then
    sleep 30
    FREE2=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ "${FREE2:-0}" -ge 18000 ]; then
      echo "[$(date +%F' '%T)] GPU free ${FREE2}MiB -> start" >>"$LOG"; break
    fi
  fi
  sleep 60
done

for DS in "${DATASETS[@]}"; do
  NAME=${CODE[$DS]:-}
  if [ -z "$NAME" ]; then
    echo "[$(date +%F' '%T)] SKIP $DS: no --test_dataset mapping, add it to CODE" | tee -a "$LOG"
    continue
  fi
  OUT=eval_${DS}_zeromode_fus_fullckpt
  echo "[$(date +%F' '%T)] === $DS (test_dataset=$NAME) ===" >>"$LOG"
  "$PY" -u test.py \
    --test_data_path "$DATA_ROOT/$DS" --test_dataset "$NAME" \
    --checkpoint_path "$CKPT" \
    --save_path "experiment/$OUT" \
    --dual_branch --dual_branch_mode zero \
    --zero_k 3 --zero_degrees 1 3 5 --zero_fuse_w 0.5 \
    > "experiment/${OUT}_stdout.log" 2>&1
  echo "[$(date +%F' '%T)] $DS exit $?" >>"$LOG"
done
echo "[$(date +%F' '%T)] zero-mode fullckpt eval done" >>"$LOG"
