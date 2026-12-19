"""Schedule utilities independent of how a schedule was produced."""

from __future__ import annotations

import numpy as np

from .env import Downtime
from .instance import Instance


class InfeasibleSchedule(ValueError):
    """A schedule violates precedence, machine capacity or downtime."""


def _check(ok: bool, msg: str) -> None:
    if not ok:  # explicit raise: unlike assert, this check survives `python -O`
        raise InfeasibleSchedule(msg)


def verify(inst: Instance, start: np.ndarray, downtime: list[Downtime] | None = None) -> float:
    """Check feasibility of start times (n, m); return the makespan.

    Raises InfeasibleSchedule on any missing start, precedence, overlap or downtime violation.
    """
    start = np.asarray(start, dtype=np.float64)
    _check(start.shape == inst.shape and not np.isnan(start).any(), "every op needs a start time")
    end = start + inst.durations
    _check(bool((start >= 0).all()), "negative start time")
    _check(bool((start[:, 1:] >= end[:, :-1] - 1e-9).all()), "job precedence violated")
    for k in range(inst.n_machines):
        sel = inst.machines == k
        s, e = start[sel], end[sel]
        if downtime:
            win = [(a, b) for kk, a, b in downtime if kk == k]
            s = np.concatenate([s, [a for a, _ in win]])
            e = np.concatenate([e, [b for _, b in win]])
        order = np.argsort(s, kind="stable")
        _check(bool((s[order][1:] >= e[order][:-1] - 1e-9).all()), f"overlap on machine {k}")
    return float(end.max())


def execute(inst: Instance, planned_start: np.ndarray) -> np.ndarray:
    """Execute a plan's machine sequences with `inst`'s (true) durations.

    Each machine processes its ops in the planned order, and every op starts
    as soon as its job and machine predecessors finish (right-shift repair).
    Sorting by planned start is a valid topological order of the plan's
    precedence graph because every planned duration is positive.
    """
    n, m = inst.shape
    order = np.argsort(planned_start.ravel(), kind="stable")
    start = np.zeros((n, m))
    job_free = np.zeros(n)
    mach_free = np.zeros(m)
    for node in order:
        j, i = divmod(int(node), m)
        k = inst.machines[j, i]
        s = max(job_free[j], mach_free[k])
        start[j, i] = s
        job_free[j] = mach_free[k] = s + inst.durations[j, i]
    return start
