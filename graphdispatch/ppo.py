"""Masked PPO (clipped surrogate) for the dispatching MDP.

Two advantage estimators, selected by PPOConfig.advantage:

* "gae"   - learned critic V(s) + GAE(gamma, lambda) on the shaped per-step
            reward (standard actor-critic PPO).
* "group" - each iteration samples `group_size` schedules per instance; every
            step of trajectory k gets A_k = (mean makespan of its group - C_k) / Z.
            A critic-free, instance-conditioned baseline (POMO's shared
            baseline / GRPO's group-relative advantage) with much lower
            variance, because instance difficulty cancels out within a group.
"""

from __future__ import annotations

import csv
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .env import N_FEATURES, JobShopEnv
from .evaluation import run_policy
from .instance import Instance, generate
from .model import ActorCritic, PolicyConfig, save_policy


@dataclass
class PPOConfig:
    n_jobs: int = 10
    n_machines: int = 10
    iterations: int = 300
    envs: int = 32              # episodes per iteration
    advantage: str = "group"    # "group" | "gae"
    group_size: int = 8         # episodes per instance when advantage == "group"
    epochs: int = 2
    minibatches: int = 4
    lr: float = 1e-3
    lr_final_frac: float = 0.1  # linear decay to lr * lr_final_frac
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    eval_every: int = 10
    # Optional warm start, e.g. "checkpoints/gnn_bc/seed{seed}/best.pt".
    init_checkpoint: str | None = None
    # Optional training shapes [[n, m], ...] used round-robin, one per iteration; overrides
    # n_jobs / n_machines (an iteration's batch must share one shape).
    sizes: list[list[int]] | None = None
    # Checkpoint selection on the validation set: mean "makespan" (only meaningful when every
    # validation instance has the same shape) or mean "gap" to the reference (scale-free).
    select_metric: str = "makespan"
    # Gradient accumulation bound: a minibatch is processed in chunks of at most this many graph
    # nodes. Changes memory only, not the update (one optimiser step per minibatch either way).
    max_chunk_nodes: int = 250_000

    def __post_init__(self) -> None:
        if self.advantage not in ("group", "gae"):
            raise ValueError(f"advantage must be 'group' or 'gae', got {self.advantage!r}")
        if self.advantage == "group" and (self.group_size < 2 or self.envs % self.group_size):
            raise ValueError("envs must be a multiple of group_size >= 2")
        if self.select_metric not in ("makespan", "gap"):
            raise ValueError(f"select_metric must be 'makespan' or 'gap', got {self.select_metric!r}")
        if self.sizes is not None and (not self.sizes or any(
                len(s) != 2 or min(s) < 1 for s in self.sizes)):
            raise ValueError(f"sizes must be a non-empty list of [n_jobs, n_machines], got {self.sizes!r}")
        if self.max_chunk_nodes < 1:
            raise ValueError("max_chunk_nodes must be positive")

    def shape(self, it: int) -> tuple[int, int]:
        """Training shape (n_jobs, n_machines) of iteration it (1-based)."""
        if self.sizes:
            n, m = self.sizes[(it - 1) % len(self.sizes)]
            return int(n), int(m)
        return self.n_jobs, self.n_machines


def masked_entropy(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    logp = torch.log_softmax(logits, dim=-1)
    return -torch.where(mask, logp.exp() * logp, torch.zeros_like(logp)).sum(-1)


def gae(rewards: np.ndarray, values: np.ndarray, gamma: float, lam: float) -> np.ndarray:
    """rewards, values: (T, B); the episode ends after step T-1 (terminal value 0)."""
    T = rewards.shape[0]
    adv = np.zeros_like(rewards)
    last = np.zeros(rewards.shape[1])
    for t in reversed(range(T)):
        next_v = values[t + 1] if t + 1 < T else 0.0
        delta = rewards[t] + gamma * next_v - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv


class PPOTrainer:
    def __init__(self, cfg: PPOConfig, policy_cfg: PolicyConfig, seed: int,
                 val_set: list[Instance], out_dir: Path) -> None:
        self.cfg, self.policy_cfg, self.seed = cfg, policy_cfg, seed
        self.val_set = val_set
        self.val_ref = np.array([i.reference or np.nan for i in val_set])
        if cfg.select_metric == "gap" and np.isnan(self.val_ref).any():
            raise ValueError("select_metric 'gap' needs a reference makespan for every validation instance")
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng([seed, 0x5EED])  # training stream != val/test seeds
        self.model = ActorCritic(policy_cfg)
        if cfg.init_checkpoint:
            ckpt = torch.load(cfg.init_checkpoint.format(seed=seed), map_location="cpu", weights_only=False)
            self.model.load_state_dict(ckpt["state_dict"])
        self.opt = torch.optim.Adam(self.model.parameters(), lr=cfg.lr)
        self.sample_gen = torch.Generator().manual_seed(seed)

    # --------------------------------------------------------------- rollout
    def collect(self, it: int = 1):
        c = self.cfg
        n_jobs, n_machines = c.shape(it)
        copies = c.group_size if c.advantage == "group" else 1
        instances = [generate(n_jobs, n_machines, self.rng) for _ in range(c.envs // copies)]
        env = JobShopEnv([inst for inst in instances for _ in range(copies)])
        T, B, N, n = env.N, env.B, env.N, env.n
        buf = {
            "feats": np.zeros((T, B, N, N_FEATURES), np.float32),
            "nbrs": np.zeros((T, B, N, 2), np.int64),
            "cand": np.zeros((T, B, n), np.int64),
            "mask": np.zeros((T, B, n), bool),
            "act": np.zeros((T, B), np.int64),
            "logp": np.zeros((T, B), np.float32),
            "val": np.zeros((T, B), np.float64),
            "rew": np.zeros((T, B), np.float64),
        }
        obs = env.observe()
        self.model.eval()
        for t in range(T):
            a, logp, v = self.model.act(obs, greedy=False, generator=self.sample_gen)
            buf["feats"][t], buf["nbrs"][t] = obs.features, obs.neighbours
            buf["cand"][t], buf["mask"][t] = obs.candidates, obs.mask
            buf["act"][t], buf["logp"][t], buf["val"][t] = a.numpy(), logp.numpy(), v.numpy()
            obs, r, _ = env.step(a.numpy())
            buf["rew"][t] = r
        ratio = env.makespan() / env.Z
        if c.advantage == "group":
            group = ratio.reshape(-1, copies)
            buf["episode_adv"] = (group.mean(axis=1, keepdims=True) - group).ravel()
        return buf, ratio

    # ---------------------------------------------------------------- update
    def update(self, buf) -> dict[str, float]:
        c = self.cfg
        if c.advantage == "gae":
            adv = gae(buf["rew"], buf["val"], c.gamma, c.gae_lambda)
            value_coef = c.value_coef
        else:
            adv = np.broadcast_to(buf["episode_adv"], buf["rew"].shape)
            value_coef = 0.0  # critic unused
        ret = adv + buf["val"]
        flat = lambda x: torch.from_numpy(np.ascontiguousarray(x.reshape(-1, *x.shape[2:])))
        feats, nbrs, cand, mask = (flat(buf[k]) for k in ("feats", "nbrs", "cand", "mask"))
        act, old_logp = flat(buf["act"]), flat(buf["logp"])
        adv_t, ret_t = flat(adv).float(), flat(ret).float()
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        size = len(act)
        mb = size // c.minibatches
        chunk = max(1, min(mb, c.max_chunk_nodes // feats.shape[1]))
        stats: dict[str, list[float]] = {k: [] for k in ("pi_loss", "v_loss", "entropy", "kl", "clip_frac")}
        self.model.train()
        for _ in range(c.epochs):
            perm = torch.randperm(size)
            for s in range(0, size - mb + 1, mb):
                ix = perm[s:s + mb]
                self.opt.zero_grad()
                acc: dict[str, float] = defaultdict(float)
                # Each chunk's loss is a mean over its states; weighting by its share of the
                # minibatch makes the accumulated gradient equal the full-minibatch gradient.
                for k in range(0, mb, chunk):
                    jx = ix[k:k + chunk]
                    w = len(jx) / mb
                    logits, value = self.model(feats[jx], nbrs[jx], cand[jx], mask[jx])
                    logp = torch.log_softmax(logits, -1).gather(1, act[jx, None]).squeeze(1)
                    ratio = (logp - old_logp[jx]).exp()
                    pi_loss = -torch.min(ratio * adv_t[jx],
                                         ratio.clamp(1 - c.clip, 1 + c.clip) * adv_t[jx]).mean()
                    v_loss = (value - ret_t[jx]).pow(2).mean()
                    ent = masked_entropy(logits, mask[jx]).mean()
                    loss = pi_loss + value_coef * v_loss - c.entropy_coef * ent
                    (loss * w).backward()
                    with torch.no_grad():
                        acc["pi_loss"] += w * pi_loss.item()
                        acc["v_loss"] += w * v_loss.item()
                        acc["entropy"] += w * ent.item()
                        acc["kl"] += w * (old_logp[jx] - logp).mean().item()
                        acc["clip_frac"] += w * ((ratio - 1).abs() > c.clip).float().mean().item()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), c.max_grad_norm)
                self.opt.step()
                for key, v in acc.items():
                    stats[key].append(v)
        out = {k: float(np.mean(v)) for k, v in stats.items()}
        y, yhat = ret.ravel(), buf["val"].ravel()
        out["explained_var"] = float(1 - np.var(y - yhat) / (np.var(y) + 1e-12))
        return out

    def validate(self) -> tuple[float, float]:
        res = run_policy(self.model, self.val_set, greedy=True)
        gap = float(res.gap(self.val_ref).mean()) if not np.isnan(self.val_ref).any() else float("nan")
        return float(res.makespan.mean()), gap

    # ------------------------------------------------------------------ loop
    def train(self) -> dict:
        c = self.cfg
        log_path = self.out / "train_log.csv"
        fields = ["iter", "seconds", "episodes", "train_cmax_over_lb", "pi_loss", "v_loss", "entropy",
                  "kl", "clip_frac", "explained_var", "val_makespan", "val_gap"]
        t0 = time.perf_counter()
        with open(log_path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            # Iteration 0 = the initial (random or warm-started) policy, which is
            # also a valid candidate for the best checkpoint.
            val_ms, val_gap = self.validate()
            best = (self._score(val_ms, val_gap), 0, val_ms, val_gap)
            save_policy(self.out / "best.pt", self.model, {"iter": 0, "seed": self.seed, "ppo": asdict(c)})
            writer.writerow({k: "" for k in fields} | {"iter": 0, "seconds": 0, "episodes": 0,
                                                        "val_makespan": f"{val_ms:.6g}", "val_gap": f"{val_gap:.6g}"})
            for it in range(1, c.iterations + 1):
                frac = 1 - (it - 1) / max(1, c.iterations - 1)
                for g in self.opt.param_groups:
                    g["lr"] = c.lr * (c.lr_final_frac + (1 - c.lr_final_frac) * frac)
                buf, ratio = self.collect(it)
                stats = self.update(buf)
                row = {"iter": it, "seconds": round(time.perf_counter() - t0, 2),
                       "episodes": it * c.envs, "train_cmax_over_lb": float(ratio.mean()), **stats,
                       "val_makespan": "", "val_gap": ""}
                if it % c.eval_every == 0 or it == c.iterations:
                    val_ms, val_gap = self.validate()
                    row["val_makespan"], row["val_gap"] = val_ms, val_gap
                    if (score := self._score(val_ms, val_gap)) < best[0]:
                        best = (score, it, val_ms, val_gap)
                        save_policy(self.out / "best.pt", self.model,
                                    {"iter": it, "seed": self.seed, "ppo": asdict(c)})
                writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
                fh.flush()
        save_policy(self.out / "last.pt", self.model, {"iter": c.iterations, "seed": self.seed, "ppo": asdict(c)})
        return {"best_val_makespan": best[2], "best_val_gap": best[3], "best_iter": best[1],
                "select_metric": c.select_metric, "train_seconds": time.perf_counter() - t0}

    def _score(self, val_ms: float, val_gap: float) -> float:
        return val_gap if self.cfg.select_metric == "gap" else val_ms
