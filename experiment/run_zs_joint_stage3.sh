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
# Isolate explicit studies from the default V2-F and the original V1 archive.
variant=v2_dual
args=("$@")
for ((i=0; i<${#args[@]}; i++)); do
    case "${args[i]}" in
        --variant) variant=${args[i+1]:?Missing variant} ;;
        --variant=*) variant=${args[i]#*=} ;;
    esac
done
case "$variant" in
    v1) suffix= ;;
    recalibrated|v2|v2_warmup|v2_dual|v3|v3_bypass|v4|v5|v5_proto|v5_shuffle|v6_a|v6_b|v6_c|v6_bc|v7_cross|v8_0|v8_a|v8_b) suffix="_$variant" ;;
    *) echo "Unknown study: $variant" >&2; exit 2 ;;
esac
JOINT_RUN=${JOINT_RUN:-${STUDY_ROOT:-experiment}/zs_joint_stage3${suffix}/${SOURCE_DATASET}_source}
TRANSFER_DEVICE=${TRANSFER_DEVICE:-cuda:0}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

mkdir -p -- "$JOINT_RUN"
"$PYTHON_BIN" -u -m zero_shot.joint_stage3 \
    --mvtec_root "$MVTEC_ROOT" --visa_root "$VISA_ROOT" --archive "$REVERSE_RUN" \
    --target_root "$TARGET_ROOT" --out "$JOINT_RUN" --device "$TRANSFER_DEVICE" \
    --v2_root "${V2_ROOT:-experiment/zs_joint_stage3_v2}" \
    --warmup_root "${WARMUP_ROOT:-experiment/zs_joint_stage3_v2_warmup}" "$@" \
    --target_dataset "$TARGET_DATASET" \
    2>&1 | tee -a "$JOINT_RUN/queue.log"
