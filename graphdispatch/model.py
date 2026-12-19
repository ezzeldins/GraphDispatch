"""Graph encoder and actor-critic policy.

Message passing exploits the structure of the disjunctive-graph state: every
operation has at most one job predecessor/successor and at most one machine
predecessor/successor, so a layer costs O(N), not a dense O(N^2) adjacency
product, and the same weights apply to any instance size:

* job arcs are implicit in the job-major node layout (node j*m+i), so job
  messages are tensor shifts along the operation axis;
* machine arcs change every step and are read with one index gather.

Layer (relation-typed GIN-style update with residual + LayerNorm):

    m_i^r = h_{nbr_r(i)}   for r in {job-pred, job-succ, machine-pred, machine-succ}
    h_i'  = LayerNorm(h_i + MLP([h_i || m_i^1 || ... || m_i^4]))

Disabling a relation zeroes its message. Disabling all of them gives the
no-message-passing "MLP" baseline with an identical parameter count.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .env import N_FEATURES, Observation

# Finite (not -inf) so masked entries give p*log p = 0, not NaN, in the entropy gradient.
MASKED_LOGIT = -1e9
RELATIONS = ("job", "machine")


@dataclass
class PolicyConfig:
    hidden: int = 32
    layers: int = 3
    relations: tuple[str, ...] = RELATIONS  # () -> no-message-passing baseline


def mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


def gather_nodes(h: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """h (B, N, d), idx (B, ...) with values in [0, N] -> (B, ..., d); N reads zeros."""
    B, _, d = h.shape
    padded = torch.cat([h, h.new_zeros(B, 1, d)], dim=1)
    flat = idx.reshape(B, -1, 1).expand(-1, -1, d)
    return padded.gather(1, flat).reshape(*idx.shape, d)


class GraphEncoder(nn.Module):
    def __init__(self, cfg: PolicyConfig, in_dim: int = N_FEATURES) -> None:
        super().__init__()
        unknown = set(cfg.relations) - set(RELATIONS)
        if unknown:
            raise ValueError(f"unknown relations {unknown}")
        d = cfg.hidden
        self.use_job = "job" in cfg.relations
        self.use_machine = "machine" in cfg.relations
        self.inp = nn.Linear(in_dim, d)
        # Input width is fixed at 5d even when relations are disabled (their
        # messages are zeros), so every variant has the same parameter count.
        self.updates = nn.ModuleList(mlp(5 * d, d, d) for _ in range(cfg.layers))
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(cfg.layers))

    def forward(self, x: torch.Tensor, mach_nbrs: torch.Tensor, n_jobs: int) -> torch.Tensor:
        h = self.inp(x)
        B, N, d = h.shape
        m = N // n_jobs
        zero = h.new_zeros(B, N, d)
        for update, norm in zip(self.updates, self.norms):
            jp = js = mp = ms = zero
            if self.use_job:
                hv = h.view(B, n_jobs, m, d)
                jp = F.pad(hv[:, :, :-1], (0, 0, 1, 0)).reshape(B, N, d)
                js = F.pad(hv[:, :, 1:], (0, 0, 0, 1)).reshape(B, N, d)
            if self.use_machine:
                mp, ms = gather_nodes(h, mach_nbrs).unbind(dim=2)
            h = norm(h + update(torch.cat([h, jp, js, mp, ms], dim=-1)))
        return h


class ActorCritic(nn.Module):
    """Scores each selectable job from [its next op's embedding || graph embedding]."""

    def __init__(self, cfg: PolicyConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden
        self.encoder = GraphEncoder(cfg)
        self.actor = mlp(2 * d, d, 1)
        self.critic = mlp(d, d, 1)

    def forward(self, feats: torch.Tensor, nbrs: torch.Tensor, cand: torch.Tensor,
                mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(feats, nbrs, cand.shape[1])
        g = h.mean(dim=1)                                   # (B, d)
        hc = gather_nodes(h, cand)                          # (B, n, d)
        logits = self.actor(torch.cat([hc, g[:, None].expand_as(hc)], dim=-1)).squeeze(-1)
        logits = logits.masked_fill(~mask, MASKED_LOGIT)
        return logits, self.critic(g).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: Observation, greedy: bool, generator: torch.Generator | None = None):
        """Choose actions for a numpy Observation. Returns (actions, logp, value) as tensors."""
        logits, value = self(*to_tensors(obs))
        logp_all = torch.log_softmax(logits, dim=-1)
        if greedy:
            a = logits.argmax(dim=-1)
        else:
            a = torch.multinomial(logp_all.exp(), 1, generator=generator).squeeze(-1)
        return a, logp_all.gather(1, a[:, None]).squeeze(1), value


def to_tensors(obs: Observation):
    return (torch.from_numpy(obs.features), torch.from_numpy(obs.neighbours),
            torch.from_numpy(obs.candidates), torch.from_numpy(obs.mask))


def save_policy(path, model: ActorCritic, extra: dict | None = None) -> None:
    cfg = model.cfg
    torch.save({"state_dict": model.state_dict(),
                "policy": {"hidden": cfg.hidden, "layers": cfg.layers, "relations": list(cfg.relations)},
                **(extra or {})}, path)


def load_policy(path) -> ActorCritic:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    p = ckpt["policy"]
    model = ActorCritic(PolicyConfig(p["hidden"], p["layers"], tuple(p["relations"])))
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()
