#!/usr/bin/env bash
set -euo pipefail
sudo apt update
sudo apt install -y python3 python3-venv python3-pip openjdk-21-jdk git unzip
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m compileall -q fedemo_ts run_all_experiments.py run_reviewer_experiments.py
python -m pytest -q tests
printf '\nSetup complete. Activate with: source %s/.venv/bin/activate\n' "$ROOT"
