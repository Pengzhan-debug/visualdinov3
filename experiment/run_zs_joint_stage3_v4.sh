#!/usr/bin/env bash
# Run inference-only controls first. Opt into training with STUDIES=v4.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export STUDIES=${STUDIES:-v3_bypass}
exec bash experiment/run_zs_joint_stage3_v2.sh "$@"
