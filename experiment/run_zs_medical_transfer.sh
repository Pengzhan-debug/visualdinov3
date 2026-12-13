#!/usr/bin/env bash
# Image-level evaluation of the saved G on the maskless medical test splits
# (substitute for the BMAD splits, which are not on disk).
set -u
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PYTHON_BIN=${PYTHON_BIN:-/media/lenovo/sda7/conda/envs/visualad/bin/python}
DATA_ROOT=${DATA_ROOT:-/media/lenovo/sda7/pz/data}
MEDICAL_RUN=${MEDICAL_RUN:-experiment/zs_region_relation_medical}
VISUALAD_CKPT=${VISUALAD_CKPT:-experiment/train_visa_split_stage3_6/final_model.pth}
TRANSFER_DEVICE=${TRANSFER_DEVICE:-cuda:0}

status=0
for spec in brain_mri:meta headct:meta OCT17:oct17; do
    dataset=${spec%%:*}
    layout=${spec##*:}
    out="$MEDICAL_RUN/$dataset"
    printf '\n=== Saved G on medical %s (layout %s) ===\n' "$dataset" "$layout"
    if "$PYTHON_BIN" -m zero_shot.region_relation_medical \
        --checkpoint "$VISUALAD_CKPT" \
        --target_root "$DATA_ROOT/$dataset" \
        --layout "$layout" \
        --out "$out" \
        --device "$TRANSFER_DEVICE"; then
        printf 'Saved %s\n' "$out/summary.json"
    else
        printf 'Medical evaluation failed for %s\n' "$dataset" >&2
        status=1
    fi
done
exit "$status"
