#!/usr/bin/env bash
# Matched V2-F rerun, private channels, region supervision, then their combination.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export STUDIES=${STUDIES:-"v6_a v6_b v6_c v6_bc"}
if (( $# == 0 )); then
    "${PYTHON_BIN:-/media/lenovo/sda7/conda/envs/visualad/bin/python}" -m zero_shot.check_task_supervision "${TRANSFER_DEVICE:-cuda:0}"
fi
exec bash experiment/run_zs_joint_stage3_v2.sh "$@"
