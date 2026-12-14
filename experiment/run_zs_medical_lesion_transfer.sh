#!/usr/bin/env bash
# Evaluate the saved G on lesion-segmentation splits with pixel metrics only.
set -u
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1

PYTHON_BIN=${PYTHON_BIN:-/media/lenovo/sda7/conda/envs/visualad/bin/python}
DATA_ROOT=${DATA_ROOT:-/media/lenovo/sda7/pz/data}
RUN_DIR=${RUN_DIR:-experiment/zs_region_relation_medical}
PIXEL_SIZE=${PIXEL_SIZE:-}
VISUALAD_CKPT=${VISUALAD_CKPT:-experiment/train_visa_split_stage3_6/final_model.pth}
TRANSFER_DEVICE=${TRANSFER_DEVICE:-cuda:0}

if [[ $# -eq 0 ]]; then
    set -- clinicdb endo Kvasir
fi

status=0
for dataset in "$@"; do
    if [[ ! "$dataset" =~ ^[[:alnum:]_-]+$ ]]; then
        printf 'Invalid dataset directory name: %s\n' "$dataset" >&2
        status=1
        continue
    fi
    out="$RUN_DIR/$dataset"
    printf '\n=== Saved G pixel metrics on %s ===\n' "$dataset"
    args=(
        "$PYTHON_BIN" -m zero_shot.region_relation_medical
        --checkpoint "$VISUALAD_CKPT" --target_root "$DATA_ROOT/$dataset"
        --layout meta --metrics pixel --out "$out" --device "$TRANSFER_DEVICE"
    )
    if [[ -n "$PIXEL_SIZE" ]]; then
        args+=(--pixel_size "$PIXEL_SIZE")
    fi
    if "${args[@]}"; then
        printf 'Saved %s\n' "$out/summary.json"
    else
        printf 'Lesion evaluation failed for %s\n' "$dataset" >&2
        status=1
    fi
done
exit "$status"
