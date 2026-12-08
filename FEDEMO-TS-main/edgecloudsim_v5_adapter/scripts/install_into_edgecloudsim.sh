#!/usr/bin/env bash
set -euo pipefail
ROOT="${1:-$HOME/EdgeCloudSim}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! -d "$ROOT/.git" ]]; then
  echo "EdgeCloudSim repository not found at $ROOT"
  echo "Clone v5.0 first: git clone --branch v5.0 https://github.com/CagataySonmez/EdgeCloudSim.git $ROOT"
  exit 2
fi
DEST="$ROOT/src/edu/boun/edgecloudsim/applications/sample_app2"
cp "$HERE"/java/*.java "$DEST/"
MAIN="$DEST/MainApp.java"
cp -n "$MAIN" "$MAIN.fedemo.bak" || true
python3 - "$MAIN" <<'PY'
from pathlib import Path
import sys
p=Path(sys.argv[1]); s=p.read_text()
old='new SampleScenarioFactory('
new='new FedemoScenarioFactory('
if new not in s:
    if old not in s:
        raise SystemExit('Could not locate SampleScenarioFactory construction in MainApp.java')
    s=s.replace(old,new)
p.write_text(s)
print('Patched', p)
PY
echo "Installed FEDEMO-TS adapter into $DEST"
echo "Run EdgeCloudSim sample_app2 with -Dfedemo.host=127.0.0.1 -Dfedemo.port=5555"
