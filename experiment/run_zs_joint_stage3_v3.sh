#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export STUDIES=${STUDIES:-"v2_dual v3"}
exec bash experiment/run_zs_joint_stage3_v2.sh "$@"
