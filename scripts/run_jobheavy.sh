#!/usr/bin/env bash
# Extension experiment: fine-tune the proposed policy on job-heavy instances, plus a control that spends the
# same 40 PPO iterations on 10x10 instances, then evaluate both on every test suite.
#
# Needs the main study's gnn_bc_ppo checkpoints and the job-heavy validation sets:
#   python scripts/make_datasets.py --only val_20x10 val_30x10 val_40x10 val_50x10   (about 2 min)
# About 30 min training + 15 min evaluation on an idle 8-core M3.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
SEEDS=${SEEDS:-"0 1 2 3 4"}
CFGS="configs/gnn_bc_ppo_jobheavy.yaml configs/gnn_bc_ppo_more10x10.yaml"

for s in $SEEDS; do
  [ -f "checkpoints/gnn_bc_ppo/seed$s/best.pt" ] || { echo "missing warm start for seed $s: run the main study first"; exit 1; }
done

# SKIP_TRAIN=1 evaluates existing checkpoints only. run_experiments skips finished seeds anyway.
if [ -z "${SKIP_TRAIN:-}" ]; then
  # shellcheck disable=SC2086
  $PY scripts/run_experiments.py --configs $CFGS --seeds $SEEDS --jobs 6
fi

# One evaluation shard per (config, seed), at most 6 at a time; greedy decoding on every test suite.
for cfg in $CFGS; do
  for s in $SEEDS; do echo "$cfg $s"; done
done | xargs -P 6 -n 2 sh -c '
  name=$(basename "$0" .yaml)
  "'"$PY"'" scripts/evaluate.py --shard "${name}_seed$1" --configs "$0" --seeds "$1" --threads 1 \
    > "results/eval_${name}_seed$1.log" 2>&1 || { echo "evaluation failed: $0 seed $1"; exit 255; }'

$PY scripts/summarize.py
$PY scripts/make_figures.py
echo "job-heavy extension finished $(date)"
