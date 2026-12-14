#!/usr/bin/env bash
# Use MVTec training for the VisA target and VisA training for all other targets.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

PYTHON_BIN=${PYTHON_BIN:-/media/lenovo/sda7/conda/envs/visualad/bin/python}
DATA_ROOT=${DATA_ROOT:-/media/lenovo/sda7/pz/data}
MVTEC_ROOT=${MVTEC_ROOT:-$DATA_ROOT/mvtec}
VISA_ROOT=${VISA_ROOT:-$DATA_ROOT/visa}
REVERSE_RUN=${REVERSE_RUN:-experiment/zs_mvtec_to_visa}
TARGET_DATASET=${TARGET_DATASET:-visa}
if [[ "$TARGET_DATASET" == visa ]]; then
    SOURCE_DATASET=mvtec
    TARGET_ROOT=${TARGET_ROOT:-$VISA_ROOT}
else
    SOURCE_DATASET=visa
    if [[ "$TARGET_DATASET" == mvtec ]]; then
        TARGET_ROOT=${TARGET_ROOT:-$MVTEC_ROOT}
    else
        TARGET_ROOT=${TARGET_ROOT:-$DATA_ROOT/$TARGET_DATASET}
    fi
fi
JOINT_RUN=${JOINT_RUN:-experiment/zs_joint_stage3/${SOURCE_DATASET}_source}
TRANSFER_DEVICE=${TRANSFER_DEVICE:-cuda:0}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

mkdir -p -- "$JOINT_RUN"
"$PYTHON_BIN" -u -m zero_shot.joint_stage3 \
    --mvtec_root "$MVTEC_ROOT" --visa_root "$VISA_ROOT" --archive "$REVERSE_RUN" \
    --target_root "$TARGET_ROOT" --out "$JOINT_RUN" --device "$TRANSFER_DEVICE" "$@" \
    --target_dataset "$TARGET_DATASET" \
    2>&1 | tee -a "$JOINT_RUN/queue.log"
