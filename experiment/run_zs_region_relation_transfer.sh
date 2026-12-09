#!/usr/bin/env bash
# Evaluate the archived A/F/G models on other target datasets.
set -u
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1

PYTHON_BIN=${PYTHON_BIN:-/media/lenovo/sda7/conda/envs/visualad/bin/python}
DATA_ROOT=${DATA_ROOT:-/media/lenovo/sda7/pz/data}
VISUALAD_CKPT=${VISUALAD_CKPT:-experiment/train_visa_split_stage3_6/final_model.pth}
TRANSFER_RUN=${TRANSFER_RUN:-experiment/zs_region_relation_transfer}
TRANSFER_DEVICE=${TRANSFER_DEVICE:-cuda:0}

if [[ $# -eq 0 ]]; then
    set -- mpdd btad
fi

status=0
for dataset in "$@"; do
    if [[ ! "$dataset" =~ ^[[:alnum:]_-]+$ ]]; then
        printf 'Invalid dataset directory name: %s\n' "$dataset" >&2
        status=1
        continue
    fi
    printf '\n=== Saved A/F/G on %s ===\n' "$dataset"
    if "$PYTHON_BIN" -m zero_shot.region_relation_transfer \
        --checkpoint "$VISUALAD_CKPT" \
        --target_root "$DATA_ROOT/$dataset" \
        --out "$TRANSFER_RUN/$dataset" \
        --device "$TRANSFER_DEVICE"; then
        printf 'Saved %s\n' "$TRANSFER_RUN/$dataset/comparison.json"
    else
        printf 'Evaluation failed for %s\n' "$dataset" >&2
        status=1
    fi
done
exit "$status"
