#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
python run_reviewer_experiments.py \
  --tasks "${FEDEMO_TASKS:-1800}" \
  --nodes "${FEDEMO_NODES:-20}" \
  --seeds "${FEDEMO_SEEDS:-42,43,44}" \
  --out "${FEDEMO_OUT:-reviewer_results}"
