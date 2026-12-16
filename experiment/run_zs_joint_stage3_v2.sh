#!/usr/bin/env bash
# Recalibrate archived joint weights, then train one V2 per source and reuse it.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

read -r -a variants <<< "${STUDIES:-recalibrated v2}"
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
        recalibrated|v2) ;;
        *) echo "Unknown study: $variant" >&2; exit 2 ;;
    esac
    for dataset in "${targets[@]}"; do
        source=visa
        if [[ $dataset == visa ]]; then source=mvtec; fi
        echo "=== $variant | $source -> $dataset ==="
        JOINT_RUN="$out_root/zs_joint_stage3_${variant}/${source}_source" \
        TARGET_DATASET="$dataset" bash experiment/run_zs_joint_stage3.sh \
            --variant "$variant" --v1_root "$v1_root" "$@"
    done
done
