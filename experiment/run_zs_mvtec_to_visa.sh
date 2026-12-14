#!/usr/bin/env bash
# Train the reverse-direction models and evaluate the official VisA test split.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

PYTHON_BIN=${PYTHON_BIN:-/media/lenovo/sda7/conda/envs/visualad/bin/python}
DATA_ROOT=${DATA_ROOT:-/media/lenovo/sda7/pz/data}
MVTEC_ROOT=${MVTEC_ROOT:-$DATA_ROOT/mvtec}
VISA_ROOT=${VISA_ROOT:-$DATA_ROOT/visa}
REVERSE_RUN=${REVERSE_RUN:-experiment/zs_mvtec_to_visa}
TRANSFER_DEVICE=${TRANSFER_DEVICE:-cuda:0}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

mkdir -p -- "$REVERSE_RUN"
"$PYTHON_BIN" -u -m zero_shot.reverse_transfer \
    --mvtec_root "$MVTEC_ROOT" --visa_root "$VISA_ROOT" \
    --out "$REVERSE_RUN" --device "$TRANSFER_DEVICE" "$@" \
    2>&1 | tee -a "$REVERSE_RUN/queue.log"
