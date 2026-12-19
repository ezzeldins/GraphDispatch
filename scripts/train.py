"""Train one method variant with one seed.

Usage: python scripts/train.py --config configs/gnn_ppo.yaml --seed 0
Outputs (in checkpoints/<name>/seed<k>/): best.pt, last.pt, train_log.csv, summary.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graphdispatch.config import load_experiment  # noqa: E402
from graphdispatch.imitation import BCTrainer, expert_trajectories  # noqa: E402
from graphdispatch.instance import Instance, load_set  # noqa: E402
from graphdispatch.ppo import PPOTrainer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="default: checkpoints/<name>/seed<seed>")
    ap.add_argument("--threads", type=int, default=1, help="torch CPU threads (1 = best for parallel runs)")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    exp = load_experiment(args.config)
    out = Path(args.out or f"checkpoints/{exp.name}/seed{args.seed}")
    val_set = [inst for path in exp.val_paths for inst in load_set(path)]

    if exp.algo == "ppo":
        result = PPOTrainer(exp.ppo, exp.policy, args.seed, val_set, out).train()
    else:
        z = np.load(exp.bc.expert_set)
        experts = [Instance(d, m) for d, m in zip(z["durations"], z["machines"])]
        data = expert_trajectories(experts, z["starts"])
        result = BCTrainer(exp.bc, exp.policy, args.seed, data, val_set, out).train()

    summary = {
        "experiment": exp.name, "label": exp.label, "algo": exp.algo, "seed": args.seed,
        "config_file": args.config, "policy": asdict(exp.policy),
        "algo_config": asdict(exp.ppo or exp.bc), **result,
        "env": {"python": platform.python_version(), "torch": torch.__version__,
                "numpy": np.__version__, "machine": platform.machine(),
                "platform": platform.platform(), "threads": args.threads},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("experiment", "seed", *result)}))


if __name__ == "__main__":
    main()
