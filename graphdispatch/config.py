"""Experiment configuration: one YAML file per method variant."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import yaml

from .imitation import BCConfig
from .model import PolicyConfig
from .ppo import PPOConfig


@dataclass
class Experiment:
    name: str
    algo: str  # "ppo" | "bc"
    label: str  # human-readable name used in tables and plots
    policy: PolicyConfig
    val_set: str | list[str]  # one .npz file, or several (e.g. one per shape)
    ppo: PPOConfig | None = None
    bc: BCConfig | None = None

    @property
    def val_paths(self) -> list[str]:
        return [self.val_set] if isinstance(self.val_set, str) else list(self.val_set)


def _build(cls, raw: dict | None):
    raw = raw or {}
    known = {f.name for f in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    if cls is PolicyConfig and "relations" in raw:
        raw = {**raw, "relations": tuple(raw["relations"])}
    return cls(**raw)


def load_experiment(path: str | Path) -> Experiment:
    raw = yaml.safe_load(Path(path).read_text())
    algo = raw["algo"]
    if algo not in ("ppo", "bc"):
        raise ValueError(f"algo must be 'ppo' or 'bc', got {algo!r}")
    return Experiment(
        name=raw["name"], algo=algo, label=raw.get("label", raw["name"]),
        policy=_build(PolicyConfig, raw.get("policy")),
        val_set=raw["val_set"],
        ppo=_build(PPOConfig, raw.get("ppo")) if algo == "ppo" else None,
        bc=_build(BCConfig, raw.get("bc")) if algo == "bc" else None,
    )
