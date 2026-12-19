"""Job-shop instances: data model, random generation and file parsing.

A JSSP instance with n jobs and m machines is fully described by two (n, m)
integer matrices. Row j lists job j's operations in technological order:

    machines[j, i]   machine that operation i of job j must run on
    durations[j, i]  its processing time

Every job visits every machine exactly once (the classic Taillard setting).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Instance:
    durations: np.ndarray  # (n, m) int64, > 0
    machines: np.ndarray  # (n, m) int64, each row a permutation of range(m)
    name: str = ""
    # Reference makespan (optimum or best known upper bound), if available.
    reference: float | None = None
    reference_is_optimal: bool = False
    meta: dict = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        d = np.asarray(self.durations, dtype=np.int64)
        mc = np.asarray(self.machines, dtype=np.int64)
        if d.ndim != 2 or d.shape != mc.shape:
            raise ValueError(f"durations {d.shape} and machines {mc.shape} must be equal 2-D shapes")
        if (d <= 0).any():
            raise ValueError("processing times must be positive")
        n, m = d.shape
        if not (np.sort(mc, axis=1) == np.arange(m)).all():
            raise ValueError("each job must visit every machine exactly once")
        object.__setattr__(self, "durations", d)
        object.__setattr__(self, "machines", mc)

    @property
    def n_jobs(self) -> int:
        return self.durations.shape[0]

    @property
    def n_machines(self) -> int:
        return self.durations.shape[1]

    @property
    def shape(self) -> tuple[int, int]:
        return self.durations.shape

    def trivial_lower_bound(self) -> float:
        """max(longest job, most loaded machine): a valid makespan lower bound."""
        job_len = self.durations.sum(axis=1).max()
        load = np.zeros(self.n_machines, dtype=np.int64)
        np.add.at(load, self.machines.ravel(), self.durations.ravel())
        return float(max(job_len, load.max()))


def generate(n_jobs: int, n_machines: int, rng: np.random.Generator,
             low: int = 1, high: int = 99, name: str = "") -> Instance:
    """Taillard-style random instance: U[low, high] times, random machine routes."""
    durations = rng.integers(low, high + 1, size=(n_jobs, n_machines))
    machines = np.stack([rng.permutation(n_machines) for _ in range(n_jobs)])
    return Instance(durations, machines, name=name)


def generate_set(n_jobs: int, n_machines: int, count: int, seed: int,
                 prefix: str = "") -> list[Instance]:
    rng = np.random.default_rng(seed)
    tag = prefix or f"r{n_jobs}x{n_machines}"
    return [generate(n_jobs, n_machines, rng, name=f"{tag}_{k:03d}") for k in range(count)]


def parse_standard(text: str, name: str = "") -> Instance:
    """Parse the OR-Library / JSPLIB 'standard' format.

    First non-comment line: ``n m``. Then n lines of m (machine, time) pairs.
    Lines starting with '#' are comments.
    """
    rows = [ln.split() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    n, m = int(rows[0][0]), int(rows[0][1])
    body = np.array([[int(v) for v in r] for r in rows[1:1 + n]], dtype=np.int64)
    if body.shape != (n, 2 * m):
        raise ValueError(f"{name}: expected {n}x{2 * m} body, got {body.shape}")
    return Instance(durations=body[:, 1::2], machines=body[:, 0::2], name=name)


def save_set(path: str | Path, instances: list[Instance]) -> None:
    """Store same-shape instances (and their references) in one .npz file."""
    ref = np.array([np.nan if i.reference is None else i.reference for i in instances])
    np.savez_compressed(
        path,
        durations=np.stack([i.durations for i in instances]),
        machines=np.stack([i.machines for i in instances]),
        names=np.array([i.name for i in instances]),
        reference=ref,
        optimal=np.array([i.reference_is_optimal for i in instances]),
    )


def load_set(path: str | Path) -> list[Instance]:
    z = np.load(path, allow_pickle=False)
    out = []
    for k in range(len(z["names"])):
        r = float(z["reference"][k])
        out.append(Instance(z["durations"][k], z["machines"][k], name=str(z["names"][k]),
                            reference=None if np.isnan(r) else r,
                            reference_is_optimal=bool(z["optimal"][k])))
    return out
