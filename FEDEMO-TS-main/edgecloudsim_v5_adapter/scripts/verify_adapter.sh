#!/usr/bin/env bash
set -euo pipefail
EDGE_ROOT="${1:-$HOME/EdgeCloudSim}"
if [[ ! -d "$EDGE_ROOT/src/edu/boun/edgecloudsim/applications/sample_app2" ]]; then
  echo "EdgeCloudSim sample_app2 not found: $EDGE_ROOT" >&2
  exit 2
fi
for f in FedemoPolicyClient.java FedemoRuntime.java FedemoEdgeOrchestrator.java FedemoMobileDeviceManager.java FedemoScenarioFactory.java; do
  test -s "$EDGE_ROOT/src/edu/boun/edgecloudsim/applications/sample_app2/$f" || { echo "Missing $f" >&2; exit 3; }
done
cd "$EDGE_ROOT/scripts/sample_app2"
./compile.sh
echo "FEDEMO-TS adapter compile check completed."
