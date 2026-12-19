#!/usr/bin/env bash
# Wait for all training and evaluation processes to end, then merge results and build figures, report and slides.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
while pgrep -f "scripts/(train|evaluate|run_experiments).py" >/dev/null || pgrep -f eval_when_ready >/dev/null; do sleep 30; done
$PY scripts/summarize.py
$PY scripts/robustness.py --seeds 0 1 2 3 4 --configs configs/gnn_bc_ppo.yaml configs/gnn_bc.yaml configs/mlp_bc_ppo.yaml
$PY scripts/make_figures.py
(cd report && node build_report.js && node build_slides.js)
echo "pipeline finished $(date)"
