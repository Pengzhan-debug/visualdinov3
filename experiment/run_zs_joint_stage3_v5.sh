#!/usr/bin/env bash
# Matched SCA anchors by default. Controls are opt-in.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export STUDIES=${STUDIES:-v5}
if (( $# == 0 )); then
    "${PYTHON_BIN:-/media/lenovo/sda7/conda/envs/visualad/bin/python}" -m zero_shot.check_anchor_guidance "${TRANSFER_DEVICE:-cuda:0}"
fi
exec bash experiment/run_zs_joint_stage3_v2.sh "$@"
