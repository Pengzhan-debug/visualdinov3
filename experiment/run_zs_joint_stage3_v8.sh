#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export STUDIES=${STUDIES:-"v8_0 v8_a v8_b"}
if (( $# == 0 )); then
    "${PYTHON_BIN:-/media/lenovo/sda7/conda/envs/visualad/bin/python}" -m zero_shot.check_interventions "${TRANSFER_DEVICE:-cuda:0}"
fi
exec bash experiment/run_zs_joint_stage3_v2.sh "$@"
