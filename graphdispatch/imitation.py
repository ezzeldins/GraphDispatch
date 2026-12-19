"""GNN-based non-RL baseline: behaviour cloning of optimal CP-SAT schedules.

Expert labels: replaying an optimal schedule's operations in order of their
start times through the environment reproduces a schedule that is at least
as good (every op can start no later than in the expert schedule), so the
label at each state is the selectable job whose next op starts first in the
expert schedule. The policy is the same ActorCritic network trained with
cross-entropy instead of PPO; its critic head is unused.
"""

from __future__ import annotations

import csv
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .env import JobShopEnv
from .evaluation import run_policy
from .instance import Instance
from .model import ActorCritic, PolicyConfig, save_policy


@dataclass
class BCConfig:
    expert_set: str = "data/expert_10x10.npz"
    epochs: int = 20
    batch_size: int = 256
    lr: float = 1e-3


def expert_trajectories(instances: list[Instance], expert_start: np.ndarray) -> dict[str, np.ndarray]:
    """Roll out the expert order; return stacked (state, label) arrays."""
    env = JobShopEnv(instances)
    rows = np.arange(env.B)[:, None]
    jobs = np.arange(env.n)[None, :]
    data: dict[str, list] = {"feats": [], "nbrs": [], "cand": [], "mask": [], "label": []}
    obs = env.observe()
    while not env.done:
        next_start = expert_start[rows, jobs, env.candidate_ops()]
        label = np.where(env.mask, next_start, np.inf).argmin(axis=1)
        for key, val in zip(("feats", "nbrs", "cand", "mask", "label"),
                            (obs.features, obs.neighbours.astype(np.int32), obs.candidates, obs.mask, label)):
            data[key].append(val)
        obs, _, _ = env.step(label)
    expert_ms = (expert_start + env.dur).reshape(env.B, -1).max(axis=1)
    if (env.makespan() > expert_ms + 1e-6).any():
        raise AssertionError("expert replay produced a worse schedule than the expert")
    return {k: np.concatenate(v) for k, v in data.items()}


class BCTrainer:
    def __init__(self, cfg: BCConfig, policy_cfg: PolicyConfig, seed: int,
                 expert: dict[str, np.ndarray], val_set: list[Instance], out_dir: Path) -> None:
        self.cfg, self.seed = cfg, seed
        self.data = {k: torch.from_numpy(v) for k, v in expert.items()}
        self.val_set = val_set
        self.val_ref = np.array([i.reference or np.nan for i in val_set])
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(seed)
        self.model = ActorCritic(policy_cfg)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=cfg.lr)

    def train(self) -> dict:
        c = self.cfg
        d = self.data
        size = len(d["label"])
        best = (np.inf, -1)
        t0 = time.perf_counter()
        with open(self.out / "train_log.csv", "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=["epoch", "seconds", "loss", "accuracy",
                                                    "val_makespan", "val_gap"])
            writer.writeheader()
            for epoch in range(1, c.epochs + 1):
                self.model.train()
                perm = torch.randperm(size)
                losses, correct = [], 0
                for s in range(0, size, c.batch_size):
                    ix = perm[s:s + c.batch_size]
                    logits, _ = self.model(d["feats"][ix], d["nbrs"][ix].long(), d["cand"][ix], d["mask"][ix])
                    loss = F.cross_entropy(logits, d["label"][ix])
                    self.opt.zero_grad()
                    loss.backward()
                    self.opt.step()
                    losses.append(loss.item())
                    correct += (logits.argmax(-1) == d["label"][ix]).sum().item()
                res = run_policy(self.model, self.val_set, greedy=True)
                val_ms = float(res.makespan.mean())
                val_gap = float(res.gap(self.val_ref).mean()) if not np.isnan(self.val_ref).any() else float("nan")
                if val_ms < best[0]:
                    best = (val_ms, epoch)
                    save_policy(self.out / "best.pt", self.model,
                                {"epoch": epoch, "seed": self.seed, "bc": asdict(c)})
                writer.writerow({"epoch": epoch, "seconds": f"{time.perf_counter() - t0:.2f}",
                                 "loss": f"{np.mean(losses):.5f}", "accuracy": f"{correct / size:.4f}",
                                 "val_makespan": f"{val_ms:.2f}", "val_gap": f"{val_gap:.3f}"})
                fh.flush()
        save_policy(self.out / "last.pt", self.model, {"epoch": c.epochs, "seed": self.seed, "bc": asdict(c)})
        return {"best_val_makespan": best[0], "best_epoch": best[1],
                "train_seconds": time.perf_counter() - t0}
