"""Batched JSSP dispatching environment over the disjunctive graph.

MDP (one episode builds one complete schedule):

* State   - disjunctive graph of all n*m operations. Job-precedence arcs are
            fixed; machine arcs connect operations already scheduled on the
            same machine in start-time order. Node features: see FEATURES.
* Action  - pick a job; its next unscheduled operation is placed at the
            earliest feasible start on its machine (left-shift insertion
            into idle gaps, as in L2D). Finished jobs are masked out, so every
            action is feasible by construction.
* Reward  - r_t = (LB_t - LB_{t+1}) / Z, where LB_t is the largest lower bound
            on any operation's completion time and Z is the instance's trivial
            makespan lower bound. The return telescopes to
            (LB_0 - C_max) / Z, so maximising it minimises the makespan, and
            the scale is the same for every instance size.
* Episode - ends after exactly n*m steps (every operation scheduled). gamma = 1.

All B instances in a batch share the same (n, m), so episodes end together.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

import numpy as np

from .instance import Instance

# Nodes are laid out job-major (node id = j * m + i), so job-precedence arcs are
# implicit (i-1 -> i). Only the changing machine arcs are passed explicitly.
MACH_PRED, MACH_SUCC = 0, 1

FEATURES = (
    "scheduled",        # 1 if the operation is already placed
    "lb_completion",    # completion-time lower bound / Z (exact if scheduled)
    "duration",         # processing time / instance max processing time
    "job_work_left",    # job work from this op onwards / Z (0 once scheduled)
    "machine_load_left",  # unscheduled work on this op's machine / Z
    "candidate",        # 1 if it is its job's next operation
    "machine_ready",    # current end of this op's machine timeline / Z
)
N_FEATURES = len(FEATURES)

# A downtime window: (machine, start, end). Known to the scheduler up front.
Downtime = tuple[int, float, float]


@dataclass
class Observation:
    features: np.ndarray    # (B, N, F) float32
    neighbours: np.ndarray  # (B, N, 2) int64 machine pred/succ; N means "none"
    candidates: np.ndarray  # (B, n) int64 node id of each job's next op (N if done)
    mask: np.ndarray        # (B, n) bool, True where the job can be dispatched


class JobShopEnv:
    def __init__(self, instances: list[Instance],
                 downtime: list[list[Downtime]] | None = None) -> None:
        if not instances:
            raise ValueError("need at least one instance")
        shapes = {inst.shape for inst in instances}
        if len(shapes) != 1:
            raise ValueError(f"all instances in a batch must share a shape, got {shapes}")
        if downtime is not None and len(downtime) != len(instances):
            raise ValueError("downtime must give one list per instance")

        self.instances = instances
        self.downtime = downtime or [[] for _ in instances]
        self.B = len(instances)
        self.n, self.m = instances[0].shape
        self.N = self.n * self.m

        self.dur = np.stack([i.durations for i in instances]).astype(np.float64)
        self.mach = np.stack([i.machines for i in instances])
        self.cum = np.cumsum(self.dur, axis=2)                       # work up to op i
        self.work_from = self.dur + self.cum[:, :, -1:] - self.cum   # work from op i on
        self.Z = np.array([i.trivial_lower_bound() for i in instances])
        self.dmax = self.dur.reshape(self.B, -1).max(axis=1)

        self.reset()

    # ------------------------------------------------------------------ core
    def reset(self) -> Observation:
        B, n, m, N = self.B, self.n, self.m, self.N
        self.t = 0
        self.next_op = np.zeros((B, n), dtype=np.int64)
        self.start = np.full((B, n, m), np.nan)
        self.end = np.full((B, n, m), np.nan)
        self.lb = self.cum.copy()
        self.mach_pred = np.full((B, N), N, dtype=np.int64)
        self.mach_succ = np.full((B, N), N, dtype=np.int64)
        self.mach_ready = np.zeros((B, m))
        self.mach_left = np.zeros((B, m))
        for b in range(B):
            np.add.at(self.mach_left[b], self.mach[b].ravel(), self.dur[b].ravel())
        # Per machine timeline: parallel sorted lists [starts, ends, node ids].
        # Downtime windows occupy the timeline with node id -1.
        self.timeline = [[[[], [], []] for _ in range(m)] for _ in range(B)]
        for b, windows in enumerate(self.downtime):
            for k, s, e in sorted(windows, key=lambda w: w[1]):
                starts, ends, ops = self.timeline[b][k]
                pos = bisect_right(starts, s)
                starts.insert(pos, float(s))
                ends.insert(pos, float(e))
                ops.insert(pos, -1)
        self._lb_max = self.lb.reshape(B, -1).max(axis=1)
        return self.observe()

    def step(self, actions: np.ndarray) -> tuple[Observation, np.ndarray, bool]:
        actions = np.asarray(actions, dtype=np.int64)
        if actions.shape != (self.B,):
            raise ValueError(f"expected {self.B} actions, got shape {actions.shape}")
        if (self.next_op[np.arange(self.B), actions] >= self.m).any():
            raise ValueError("action selects a finished job")
        for b in range(self.B):
            self._dispatch(b, int(actions[b]))
        self.t += 1
        lb_max = self.lb.reshape(self.B, -1).max(axis=1)
        reward = (self._lb_max - lb_max) / self.Z
        self._lb_max = lb_max
        return self.observe(), reward, self.done

    def _dispatch(self, b: int, j: int) -> None:
        i = int(self.next_op[b, j])
        k = int(self.mach[b, j, i])
        p = float(self.dur[b, j, i])
        node = j * self.m + i
        ready = float(self.end[b, j, i - 1]) if i > 0 else 0.0

        starts, ends, ops = self.timeline[b][k]
        pos, s = earliest_slot(starts, ends, ready, p)
        starts.insert(pos, s)
        ends.insert(pos, s + p)
        ops.insert(pos, node)

        # Re-link machine arcs around the new node, skipping downtime entries.
        pred = next((ops[q] for q in range(pos - 1, -1, -1) if ops[q] >= 0), self.N)
        succ = next((ops[q] for q in range(pos + 1, len(ops)) if ops[q] >= 0), self.N)
        self.mach_pred[b, node] = pred
        self.mach_succ[b, node] = succ
        if pred != self.N:
            self.mach_succ[b, pred] = node
        if succ != self.N:
            self.mach_pred[b, succ] = node

        self.start[b, j, i] = s
        self.end[b, j, i] = s + p
        self.lb[b, j, i:] = s + p + self.cum[b, j, i:] - self.cum[b, j, i]
        self.next_op[b, j] = i + 1
        self.mach_left[b, k] -= p
        self.mach_ready[b, k] = max(self.mach_ready[b, k], s + p)

    # ------------------------------------------------------------- queries
    @property
    def done(self) -> bool:
        return self.t >= self.N

    @property
    def mask(self) -> np.ndarray:
        return self.next_op < self.m

    def candidate_ops(self) -> np.ndarray:
        """(B, n) operation index of each job's next op, clipped to m-1."""
        return np.minimum(self.next_op, self.m - 1)

    def makespan(self) -> np.ndarray:
        if not self.done:
            raise RuntimeError("makespan is defined only once every op is scheduled")
        return self.end.reshape(self.B, -1).max(axis=1)

    def machine_sequences(self, b: int) -> list[list[int]]:
        """Node ids on each machine in start order (downtime excluded)."""
        return [[o for o in tl[2] if o >= 0] for tl in self.timeline[b]]

    def observe(self) -> Observation:
        B, n, m, N = self.B, self.n, self.m, self.N
        Z = self.Z[:, None, None]
        mask = self.mask
        scheduled = ~np.isnan(self.end)
        cand_flag = np.zeros((B, n, m), dtype=bool)
        jj = np.broadcast_to(np.arange(n), (B, n))
        bb = np.broadcast_to(np.arange(B)[:, None], (B, n))
        cand_flag[bb[mask], jj[mask], self.next_op[mask]] = True

        f = np.empty((B, n, m, N_FEATURES), dtype=np.float32)
        f[..., 0] = scheduled
        f[..., 1] = self.lb / Z
        f[..., 2] = self.dur / self.dmax[:, None, None]
        f[..., 3] = np.where(scheduled, 0.0, self.work_from) / Z
        f[..., 4] = np.take_along_axis(self.mach_left, self.mach.reshape(B, -1), 1).reshape(B, n, m) / Z
        f[..., 5] = cand_flag
        f[..., 6] = np.take_along_axis(self.mach_ready, self.mach.reshape(B, -1), 1).reshape(B, n, m) / Z

        nbrs = np.stack([self.mach_pred, self.mach_succ], axis=-1)

        cand = np.where(mask, np.arange(n) * m + self.candidate_ops(), N)
        return Observation(f.reshape(B, N, N_FEATURES), nbrs, cand, mask.copy())


def earliest_slot(starts: list[float], ends: list[float], ready: float, p: float) -> tuple[int, float]:
    """Earliest start >= ready of a length-p job on a sorted, disjoint timeline.

    Returns (insert position, start time). Placing the op in an idle gap never
    moves already scheduled ops (permissible left shift).
    """
    i = bisect_right(ends, ready)  # every interval before i ends by `ready`
    s = ready
    while i < len(starts) and s + p > starts[i]:
        s = max(s, ends[i])
        i += 1
    return i, s
