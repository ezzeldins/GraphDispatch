"""Benchmark CPU vs Apple-GPU (MPS) for the two costs of PPO training, across instance sizes.

1. Rollout step: 32 environments step together; the policy runs on the device, so every step pays
   observation upload + forward + action download (the environment itself is NumPy on the CPU).
2. PPO update: forward + backward + Adam step on a minibatch with a fixed node budget
   (default 100k nodes = the 10x10 minibatch size), which is how large-size training would be batched.

Times are medians over repeats; MPS work is synchronised before each clock read.

Usage: python scripts/bench_device.py --sizes 10x10 20x20 30x20 50x20
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graphdispatch.env import JobShopEnv  # noqa: E402
from graphdispatch.instance import generate  # noqa: E402
from graphdispatch.model import ActorCritic, PolicyConfig  # noqa: E402


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def obs_to(obs, device):
    return (torch.from_numpy(obs.features).to(device), torch.from_numpy(obs.neighbours).to(device),
            torch.from_numpy(obs.candidates).to(device), torch.from_numpy(obs.mask).to(device))


def bench_rollout(n: int, m: int, device: torch.device, envs: int, steps: int, seed: int) -> tuple[float, float]:
    """Median ms per batched step: (total, environment only)."""
    rng = np.random.default_rng(seed)
    env = JobShopEnv([generate(n, m, rng) for _ in range(envs)])
    model = ActorCritic(PolicyConfig()).to(device).eval()
    obs = env.observe()
    total, env_only = [], []
    with torch.no_grad():
        for k in range(min(steps + 3, n * m)):
            sync(device)
            t0 = time.perf_counter()
            logits, _ = model(*obs_to(obs, device))
            a = logits.argmax(-1).cpu().numpy()          # download forces completion of the forward
            t1 = time.perf_counter()
            obs, _, _ = env.step(a)
            t2 = time.perf_counter()
            if k >= 3:                                   # skip warm-up (kernel compilation on MPS)
                total.append(t2 - t0)
                env_only.append(t2 - t1)
    return 1e3 * statistics.median(total), 1e3 * statistics.median(env_only)


def bench_update(n: int, m: int, device: torch.device, node_budget: int, reps: int, seed: int) -> float:
    """Median ms per minibatch update (forward + backward + optimiser step)."""
    rng = np.random.default_rng(seed)
    B = max(1, node_budget // (n * m))
    env = JobShopEnv([generate(n, m, rng) for _ in range(B)])
    for _ in range((n * m) // 2):                        # mid-episode states: realistic machine arcs
        env.step(np.array([int(np.flatnonzero(row)[rng.integers(row.sum())]) for row in env.mask]))
    feats, nbrs, cand, mask = obs_to(env.observe(), device)
    act = mask.float().argmax(-1)
    model = ActorCritic(PolicyConfig()).to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    times = []
    for k in range(reps + 2):
        sync(device)
        t0 = time.perf_counter()
        logits, value = model(feats, nbrs, cand, mask)
        loss = -torch.log_softmax(logits, -1).gather(1, act[:, None]).mean() + value.pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sync(device)
        if k >= 2:
            times.append(time.perf_counter() - t0)
    return 1e3 * statistics.median(times)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", nargs="+", default=["10x10", "20x20", "30x20", "50x20"])
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--node-budget", type=int, default=100_000)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--cpu-threads", nargs="+", type=int, default=[1, 4])
    args = ap.parse_args()

    devices = [("cpu", t) for t in args.cpu_threads]
    if torch.backends.mps.is_available():
        devices.append(("mps", 1))
    else:
        print("note: MPS not available; CPU only")

    print(f"torch {torch.__version__}; rollout = {args.envs} envs; update = ~{args.node_budget:,} nodes\n")
    print(f"{'size':>6} {'device':>8} | {'step ms':>8} {'env ms':>7} | {'update ms':>9} {'Mnodes/s':>8}")
    for size in args.sizes:
        n, m = map(int, size.split("x"))
        for dev, threads in devices:
            torch.set_num_threads(threads)
            device = torch.device(dev)
            step, env_ms = bench_rollout(n, m, device, args.envs, args.steps, seed=0)
            upd = bench_update(n, m, device, args.node_budget, args.reps, seed=1)
            nodes = (args.node_budget // (n * m)) * n * m
            name = f"cpu x{threads}" if dev == "cpu" else "mps"
            print(f"{size:>6} {name:>8} | {step:8.1f} {env_ms:7.2f} | {upd:9.1f} {nodes / upd / 1e3:8.2f}", flush=True)


if __name__ == "__main__":
    main()
