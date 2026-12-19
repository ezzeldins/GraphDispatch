"""Run policies and rules on instance sets; collect makespans, schedules, runtime."""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from .env import Downtime, JobShopEnv
from .instance import Instance
from .model import ActorCritic
from .rules import run_rule

MAX_NODES_PER_BATCH = 120_000  # B * n * m per forward pass; keeps memory bounded


@dataclass
class RunResult:
    makespan: np.ndarray  # (I,)
    start: list[np.ndarray]  # per instance (n, m), best schedule found
    seconds: float  # wall-clock for the whole set

    def gap(self, reference: np.ndarray) -> np.ndarray:
        return 100.0 * (self.makespan - reference) / reference


def _batches(instances: list[Instance], copies: int):
    """Yield index lists of same-shape instances sized so B * copies * n * m stays bounded."""
    by_shape: dict[tuple, list[int]] = defaultdict(list)
    for k, inst in enumerate(instances):
        by_shape[inst.shape].append(k)
    for (n, m), idx in by_shape.items():
        per_batch = max(1, MAX_NODES_PER_BATCH // (n * m * copies))
        for c in range(0, len(idx), per_batch):
            yield idx[c:c + per_batch]


def run_policy(model: ActorCritic, instances: list[Instance], greedy: bool = True,
               samples: int = 1, seed: int = 0,
               downtime: list[list[Downtime]] | None = None) -> RunResult:
    """Greedy decoding, or best-of-`samples` sampled schedules per instance."""
    copies = 1 if greedy else samples
    gen = torch.Generator().manual_seed(seed)
    best = np.full(len(instances), np.inf)
    starts: list[np.ndarray | None] = [None] * len(instances)
    model.eval()
    t0 = time.perf_counter()
    for idx in _batches(instances, copies):
        batch = [instances[k] for k in idx for _ in range(copies)]
        dt = None if downtime is None else [downtime[k] for k in idx for _ in range(copies)]
        env = JobShopEnv(batch, dt)
        obs = env.observe()
        while not env.done:
            a, _, _ = model.act(obs, greedy=greedy, generator=gen)
            obs, _, _ = env.step(a.numpy())
        ms = env.makespan().reshape(len(idx), copies)
        arg = ms.argmin(axis=1)
        for r, k in enumerate(idx):
            best[k] = ms[r, arg[r]]
            starts[k] = env.start[r * copies + arg[r]].copy()
    return RunResult(best, starts, time.perf_counter() - t0)


def run_dispatch_rule(name: str, instances: list[Instance], seed: int = 0,
                      downtime: list[list[Downtime]] | None = None) -> RunResult:
    best = np.zeros(len(instances))
    starts: list[np.ndarray | None] = [None] * len(instances)
    t0 = time.perf_counter()
    for idx in _batches(instances, 1):
        env = JobShopEnv([instances[k] for k in idx],
                         None if downtime is None else [downtime[k] for k in idx])
        ms = run_rule(env, name, seed=seed)
        for r, k in enumerate(idx):
            best[k] = ms[r]
            starts[k] = env.start[r].copy()
    return RunResult(best, starts, time.perf_counter() - t0)


def references(instances: list[Instance]) -> np.ndarray:
    ref = np.array([np.nan if i.reference is None else i.reference for i in instances])
    if np.isnan(ref).any():
        raise ValueError("some instances have no reference makespan")
    return ref
