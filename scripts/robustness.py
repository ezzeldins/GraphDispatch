"""Robustness experiments on the 10x10 test set (never seen in training).

1. Duration uncertainty - every method plans with noisy estimates
   p_hat = max(1, round(p * (1 + U(-delta, delta)))) and the plan's machine
   sequences are executed with the true durations (right-shift repair).
   Gap is measured against the true optimum.
2. Machine downtime - each machine is unavailable for one random window
   (probability 0.5), known when planning. Policies were never trained with
   downtime. Gap is measured against CP-SAT solving the same instance with
   the windows as fixed intervals.

Usage: python scripts/robustness.py --configs configs/gnn_bc_ppo.yaml ... --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graphdispatch import cpsat  # noqa: E402
from graphdispatch.evaluation import run_dispatch_rule, run_policy  # noqa: E402
from graphdispatch.instance import Instance, load_set  # noqa: E402
from graphdispatch.model import load_policy  # noqa: E402
from graphdispatch.schedule import execute, verify  # noqa: E402

RULES = ["FDD/MWKR", "MWKR", "SPT"]
DELTAS = [0.0, 0.1, 0.2, 0.3]


def noisy(inst: Instance, delta: float, rng: np.random.Generator) -> Instance:
    est = np.maximum(1, np.rint(inst.durations * (1 + rng.uniform(-delta, delta, inst.shape))))
    return Instance(est.astype(np.int64), inst.machines, name=inst.name)


def downtime_windows(inst: Instance, rng: np.random.Generator) -> list[tuple[int, float, float]]:
    z = inst.trivial_lower_bound()
    out = []
    for k in range(inst.n_machines):
        if rng.random() < 0.5:
            a = float(np.rint(rng.uniform(0, 0.6 * z)))
            out.append((k, a, a + float(np.rint(rng.uniform(0.05, 0.15) * z))))
    return out


def load_policies(configs: list[str], seeds: list[int]):
    out = {}
    for cfg in configs:
        raw = yaml.safe_load(Path(cfg).read_text())
        for seed in seeds:
            ckpt = Path("checkpoints") / raw["name"] / f"seed{seed}" / "best.pt"
            if ckpt.exists():
                out[(raw["label"], seed)] = load_policy(ckpt)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--test", default="data/test_10x10.npz")
    ap.add_argument("--cpsat-seconds", type=float, default=5.0)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    torch.set_num_threads(4)
    test = load_set(args.test)
    true_opt = np.array([i.reference for i in test])
    policies = load_policies(args.configs, args.seeds)
    out = Path(args.out)

    # ---------------------------------------------------- duration uncertainty
    rows = []
    for delta in DELTAS:
        rng = np.random.default_rng([7, int(delta * 100)])
        est = [noisy(i, delta, rng) for i in test]
        plans: dict[tuple[str, int], list[np.ndarray]] = {}
        for rule in RULES:
            plans[(rule, 0)] = run_dispatch_rule(rule, est).start
        for key, model in policies.items():
            plans[key] = run_policy(model, est, greedy=True).start
        plans[("CP-SAT (on estimates)", 0)] = [cpsat.solve(e, time_limit=args.cpsat_seconds).start for e in est]
        for (method, seed), starts in plans.items():
            for inst, plan, ref in zip(test, starts, true_opt):
                realised = verify(inst, execute(inst, plan))
                rows.append({"delta": delta, "method": method, "seed": seed, "instance": inst.name,
                             "makespan": realised, "reference": ref, "gap": 100 * (realised - ref) / ref})
        print(f"delta={delta}: done", flush=True)
    _write(out / "robust_noise.csv", rows)

    # ---------------------------------------------------------- downtime
    rng = np.random.default_rng(11)
    windows = [downtime_windows(i, rng) for i in test]
    refs = []
    for inst, w in zip(test, windows):
        refs.append(cpsat.solve(inst, time_limit=args.cpsat_seconds * 2, downtime=w).makespan)
    rows = []
    results = {(r, 0): run_dispatch_rule(r, test, downtime=windows) for r in RULES}
    results.update({k: run_policy(m, test, greedy=True, downtime=windows) for k, m in policies.items()})
    for (method, seed), res in results.items():
        for inst, w, start, ms, ref in zip(test, windows, res.start, res.makespan, refs):
            if abs(verify(inst, start, w) - ms) > 1e-6:
                raise AssertionError(f"{method}: makespan does not match its schedule on {inst.name}")
            rows.append({"method": method, "seed": seed, "instance": inst.name, "n_windows": len(w),
                         "makespan": ms, "reference": ref, "gap": 100 * (ms - ref) / ref})
    _write(out / "robust_downtime.csv", rows)
    print("wrote robust_noise.csv and robust_downtime.csv")


def _write(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
