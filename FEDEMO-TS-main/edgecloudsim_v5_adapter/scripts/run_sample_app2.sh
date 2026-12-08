#!/usr/bin/env bash
set -euo pipefail
EDGE_ROOT="${1:-$HOME/EdgeCloudSim}"
export JAVA_TOOL_OPTIONS="${JAVA_TOOL_OPTIONS:-} -Dfedemo.host=127.0.0.1 -Dfedemo.port=${FEDEMO_PORT:-5555} -Dedgecloudsim.seed=${FEDEMO_SEED:-42}"
cd "$EDGE_ROOT/scripts/sample_app2"
./compile.sh
./run_scenarios.sh "${EDGE_PARALLEL:-1}" "${EDGE_ITERATIONS:-1}"
