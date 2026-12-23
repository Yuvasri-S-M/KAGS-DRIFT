#!/usr/bin/env bash
# Linux / macOS: create a virtual environment, install, train a demo model, run the bank replay demo.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
kags-drift train --clients 600 --out models/gbm.joblib
kags-drift demo --model models/gbm.joblib --html-out demo_out/console.html
echo "Open demo_out/console.html in a browser."
