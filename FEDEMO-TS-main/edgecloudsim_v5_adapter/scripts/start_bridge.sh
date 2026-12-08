#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
exec python -m fedemo_ts.bridge_server --host 127.0.0.1 --port "${FEDEMO_PORT:-5555}" --nodes "${FEDEMO_NODES:-20}" --seed "${FEDEMO_SEED:-42}" --out "${FEDEMO_BRIDGE_OUT:-edgecloudsim_bridge_results}"
