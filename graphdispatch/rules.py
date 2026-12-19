"""Priority dispatching rules, run through the same environment as the agents.

Using the identical schedule builder (left-shift insertion) means rules and
learned policies differ only in *which* job they pick at each step.

Each rule maps the environment state to a (B, n) score; the job with the
lowest score among the selectable ones is dispatched (ties -> lowest index).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .env import JobShopEnv


def _take(arr: np.ndarray, env: JobShopEnv) -> np.ndarray:
    """Value of `arr` (B, n, m) at each job's next operation -> (B, n)."""
    return np.take_along_axis(arr, env.candidate_ops()[..., None], axis=2)[..., 0]


def spt(env: JobShopEnv, rng: np.random.Generator) -> np.ndarray:
    """Shortest Processing Time of the next operation."""
    return _take(env.dur, env)


def mwkr(env: JobShopEnv, rng: np.random.Generator) -> np.ndarray:
    """Most Work Remaining in the job."""
    return -_take(env.work_from, env)


def mor(env: JobShopEnv, rng: np.random.Generator) -> np.ndarray:
    """Most Operations Remaining in the job."""
    return (env.next_op - env.m).astype(np.float64)


def fifo(env: JobShopEnv, rng: np.random.Generator) -> np.ndarray:
    """First In First Out: the job whose next op became ready earliest."""
    i = env.candidate_ops()
    prev = np.take_along_axis(env.end, np.maximum(i - 1, 0)[..., None], axis=2)[..., 0]
    return np.where(i == 0, 0.0, prev)


def fdd_mwkr(env: JobShopEnv, rng: np.random.Generator) -> np.ndarray:
    """Flow Due Date / Most Work Remaining (Sels et al., 2012).

    The makespan-oriented ratio analogue of the critical-ratio rule, which
    needs due dates that the static JSSP does not have.
    """
    return _take(env.cum, env) / _take(env.work_from, env)


def random_rule(env: JobShopEnv, rng: np.random.Generator) -> np.ndarray:
    return rng.random(env.next_op.shape)


RULES: dict[str, Callable[[JobShopEnv, np.random.Generator], np.ndarray]] = {
    "SPT": spt,
    "MWKR": mwkr,
    "MOR": mor,
    "FIFO": fifo,
    "FDD/MWKR": fdd_mwkr,
    "Random": random_rule,
}


def run_rule(env: JobShopEnv, name: str, seed: int = 0) -> np.ndarray:
    """Roll out a rule to completion on a freshly reset env; return makespans."""
    rule = RULES[name]
    rng = np.random.default_rng(seed)
    env.reset()
    while not env.done:
        score = np.where(env.mask, rule(env, rng), np.inf)
        env.step(score.argmin(axis=1))
    return env.makespan()
