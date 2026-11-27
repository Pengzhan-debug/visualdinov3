#!/bin/bash
set -e
PY=/media/lenovo/sda7/conda/envs/visualad/bin/python
CKPT=experiment/train_visa_split_stage3_6/final_model.pth
ROOT=/media/lenovo/sda7/pz/data/mvtec
cd /media/lenovo/sda6/data/pz/visualad_dinov3
for V in a0 a1; do
  echo "=== $V start $(date) ==="
  PYTHONPATH=. $PY -u -m zero_shot.eval --checkpoint $CKPT --target_root $ROOT \
    --variant $V --out experiment/zs_eval/mvtec_$V
  echo "=== $V done $(date) ==="
done
