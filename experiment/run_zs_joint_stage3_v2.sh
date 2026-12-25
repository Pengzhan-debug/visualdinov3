#!/usr/bin/env bash
# Default to the verified V2-F dual-calibration evaluation. Other studies are opt-in.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

read -r -a variants <<< "${STUDIES:-v2_dual}"
read -r -a targets <<< "${TARGETS:-mvtec visa dagm dtd btad brain_mri headct mpdd sdd OCT17 clinicdb endo Kvasir}"
v1_root=${V1_ROOT:-experiment/zs_joint_stage3}
out_root=${STUDY_ROOT:-experiment}
if (( ${#targets[@]} == 0 || ${#variants[@]} == 0 )); then
    echo 'Provide at least one study and target' >&2
    exit 2
fi
if [[ -n ${TARGET_ROOT:-} && ${#targets[@]} -gt 1 ]]; then
    echo 'Use TARGET_ROOT only when running one target' >&2
    exit 2
fi
if (( $# > 1 )) || [[ $# == 1 && $1 != --prepare_only ]]; then
    echo 'Usage: bash experiment/run_zs_joint_stage3_v2.sh [--prepare_only]' >&2
    exit 2
fi
for variant in "${variants[@]}"; do
    case "$variant" in
        recalibrated|v2|v2_warmup|v2_dual|v3|v3_bypass|v4|v5|v5_proto|v5_shuffle|v6_a|v6_b|v6_c|v6_bc|v7_cross|v8_0|v8_a|v8_b) ;;
        *) echo "Unknown study: $variant" >&2; exit 2 ;;
    esac
    for dataset in "${targets[@]}"; do
        source=visa
        if [[ $dataset == visa ]]; then source=mvtec; fi
        echo "=== $variant | $source -> $dataset ==="
        JOINT_RUN="$out_root/zs_joint_stage3_${variant}/${source}_source" \
        TARGET_DATASET="$dataset" bash experiment/run_zs_joint_stage3.sh \
            --variant "$variant" --v1_root "$v1_root" \
            --v3_root "${V3_ROOT:-$out_root/zs_joint_stage3_v3}" "$@"
    done
    if [[ $variant == v2_warmup && $# == 0 ]]; then
        "${PYTHON_BIN:-/media/lenovo/sda7/conda/envs/visualad/bin/python}" -m zero_shot.calibration_study \
            --root "$out_root/zs_joint_stage3_v2_warmup" --targets "${targets[@]}"
    elif [[ ( $variant == v2_dual || $variant == v3 || $variant == v3_bypass || $variant == v4 || $variant == v5* || $variant == v6_* || $variant == v7_cross || $variant == v8_* ) && $# == 0 ]]; then
        "${PYTHON_BIN:-/media/lenovo/sda7/conda/envs/visualad/bin/python}" -m zero_shot.dual_stage3 \
            --root "$out_root/zs_joint_stage3_${variant}" --variant "$variant" --targets "${targets[@]}"
    fi
done
