#!/usr/bin/env bash
# Evaluate the saved VisA G checkpoint on the BMAD localization test splits.
set -u
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1

PYTHON_BIN=${PYTHON_BIN:-/media/lenovo/sda7/conda/envs/visualad/bin/python}
DATA_ROOT=${DATA_ROOT:-/media/lenovo/sda7/pz/data}
BMAD_ROOT=${BMAD_ROOT:-$DATA_ROOT/BMAD}
BMAD_RUN=${BMAD_RUN:-experiment/zs_region_relation_bmad}
BMAD_PIXEL_SIZE=${BMAD_PIXEL_SIZE:-128}
VISUALAD_CKPT=${VISUALAD_CKPT:-experiment/train_visa_split_stage3_6/final_model.pth}
TRANSFER_DEVICE=${TRANSFER_DEVICE:-cuda:0}

if [[ $# -eq 0 ]]; then
    set -- Brain Liver Retina_RESC
fi

status=0
for dataset in "$@"; do
    if [[ ! "$dataset" =~ ^[[:alnum:]_-]+$ ]]; then
        printf 'Invalid BMAD dataset directory name: %s\n' "$dataset" >&2
        status=1
        continue
    fi
    out="$BMAD_RUN/$dataset"
    printf '\n=== Saved G on BMAD %s ===\n' "$dataset"
    if "$PYTHON_BIN" -m generate_dataset_json.bmad \
        --root "$BMAD_ROOT/$dataset" --out "$out/bmad_test.json" &&
        "$PYTHON_BIN" -m zero_shot.region_relation_transfer \
        --checkpoint "$VISUALAD_CKPT" --target_root "$BMAD_ROOT/$dataset" \
        --target_manifest "$out/bmad_test.json" --out "$out" \
        --pixel_size "$BMAD_PIXEL_SIZE" --device "$TRANSFER_DEVICE"; then
        printf 'Saved %s\n' "$out/summary.json"
    else
        printf 'BMAD evaluation failed for %s\n' "$dataset" >&2
        status=1
    fi
done
exit "$status"
