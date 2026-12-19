#!/usr/bin/env bash
# Reproduce every reported number from scratch (about 4 h on an idle 8-core Apple M3: main study about 3 h,
# job-heavy extension about 45 min).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
JOBS=${JOBS:-6}
SEEDS=${SEEDS:-"0 1 2 3 4"}

$PY scripts/download_benchmarks.py
$PY scripts/make_datasets.py                       # CP-SAT references + expert schedules

# Phase A: imitation warm starts (and the from-scratch ablation, which needs none).
$PY scripts/run_experiments.py --jobs "$JOBS" --seeds $SEEDS \
    --configs configs/gnn_bc.yaml configs/mlp_bc.yaml configs/gnn_bc_jobonly.yaml configs/gnn_ppo.yaml
# Phase B: PPO fine-tuning from the seed-matched warm starts.
$PY scripts/run_experiments.py --jobs "$JOBS" --seeds $SEEDS \
    --configs configs/gnn_bc_ppo.yaml configs/mlp_bc_ppo.yaml configs/gnn_bc_ppo_jobonly.yaml configs/gnn_bc_ppo_gae.yaml

# Evaluation of the main study: one shard per method family, run in parallel, then merged.
# The extension configs (gnn_bc_ppo_jobheavy, gnn_bc_ppo_more10x10) are trained and evaluated by run_jobheavy.sh.
MAIN_CONFIGS="configs/gnn_bc.yaml configs/mlp_bc.yaml configs/gnn_bc_jobonly.yaml configs/gnn_ppo.yaml
              configs/gnn_bc_ppo.yaml configs/mlp_bc_ppo.yaml configs/gnn_bc_ppo_jobonly.yaml configs/gnn_bc_ppo_gae.yaml"
SAMPLED=(--sample-suites 10x10)   # best-of-32 on the main test set only (cost grows ~N^2)
pids=()
$PY scripts/evaluate.py --shard rules --rules --cpsat --seeds $SEEDS & pids+=($!)
for cfg in $MAIN_CONFIGS; do
    name=$(basename "$cfg" .yaml)
    case "$name" in
        gnn_bc_ppo|gnn_bc|mlp_bc_ppo) extra=("${SAMPLED[@]}") ;;   # best-of-32 for the headline methods
        *) extra=() ;;
    esac
    $PY scripts/evaluate.py --shard "$name" --threads 1 --seeds $SEEDS --configs "$cfg" \
        ${extra[@]+"${extra[@]}"} & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done   # propagate any shard failure (set -e)
$PY scripts/summarize.py
$PY scripts/robustness.py --seeds $SEEDS \
    --configs configs/gnn_bc_ppo.yaml configs/gnn_bc.yaml configs/mlp_bc_ppo.yaml

# Extension (report Section 6.7): job-heavy fine-tuning and its control. It ends by merging every shard
# (scripts/summarize.py) and building all figures and tables (scripts/make_figures.py).
SEEDS="$SEEDS" PY="$PY" bash scripts/run_jobheavy.sh
