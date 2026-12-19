"""Exact/anytime reference solver: OR-Tools CP-SAT interval model."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .env import Downtime
from .instance import Instance


@dataclass
class SolveResult:
    makespan: float
    optimal: bool
    lower_bound: float
    seconds: float
    start: np.ndarray  # (n, m)


def solve(inst: Instance, time_limit: float = 10.0, workers: int = 8, seed: int = 0,
          downtime: list[Downtime] | None = None) -> SolveResult:
    from ortools.sat.python import cp_model

    n, m = inst.shape
    d = inst.durations.tolist()
    mc = inst.machines.tolist()
    horizon = int(inst.durations.sum()) + int(max((e for _, _, e in downtime or []), default=0))

    model = cp_model.CpModel()
    starts = [[model.new_int_var(0, horizon, f"s{j}_{i}") for i in range(m)] for j in range(n)]
    per_machine: list[list] = [[] for _ in range(m)]
    for j in range(n):
        for i in range(m):
            iv = model.new_fixed_size_interval_var(starts[j][i], d[j][i], f"iv{j}_{i}")
            per_machine[mc[j][i]].append(iv)
            if i > 0:
                model.add(starts[j][i] >= starts[j][i - 1] + d[j][i - 1])
    for k, a, b in downtime or []:
        per_machine[k].append(model.new_fixed_size_interval_var(int(a), int(b - a), f"down{k}_{a}"))
    for ivs in per_machine:
        model.add_no_overlap(ivs)
    cmax = model.new_int_var(0, horizon, "cmax")
    for j in range(n):
        model.add(cmax >= starts[j][m - 1] + d[j][m - 1])
    model.minimize(cmax)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_workers = workers
    solver.parameters.random_seed = seed
    t0 = time.perf_counter()
    status = solver.solve(model)
    elapsed = time.perf_counter() - t0
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"CP-SAT found no solution for {inst.name} in {time_limit}s")
    start = np.array([[solver.value(starts[j][i]) for i in range(m)] for j in range(n)], dtype=np.float64)
    return SolveResult(makespan=float(solver.objective_value), optimal=status == cp_model.OPTIMAL,
                       lower_bound=float(solver.best_objective_bound), seconds=elapsed, start=start)
