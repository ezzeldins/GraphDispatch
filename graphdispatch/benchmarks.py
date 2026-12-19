"""Public JSSP benchmark instances (OR-Library / Taillard) via the JSPLIB mirror.

Instances and their optimum / best-known bounds come from
https://github.com/tamy0612/JSPLIB (instances.json). The instances themselves
originate from Taillard (1993), Fisher & Thompson (1963), Lawrence (1984),
Adams et al. (1988), Applegate & Cook (1991), Storer et al. (1992) and
Yamada & Nakano (1992); see the README for citations.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .instance import Instance, parse_standard

DEFAULT_ROOT = Path("data/benchmarks")
FAMILIES = ("ta", "ft", "la", "abz", "orb", "swv", "yn")
# orb07 contains a zero-duration operation; the environment (and its correctness tests) assume
# strictly positive processing times, so it is excluded rather than altered.
EXCLUDED = ("orb07",)


def _family(name: str) -> str:
    return re.match(r"[a-z]+", name).group(0)


def load_benchmarks(families: tuple[str, ...] = FAMILIES, root: Path = DEFAULT_ROOT) -> list[Instance]:
    """Load downloaded instances with reference = optimum or best upper bound."""
    root = Path(root)
    meta = json.loads((root / "instances.json").read_text())
    out = []
    for entry in meta:
        name = entry["name"]
        if _family(name) not in families or name in EXCLUDED:
            continue
        path = root / "instances" / name
        if not path.exists():
            raise FileNotFoundError(f"{path} missing - run scripts/download_benchmarks.py")
        inst = parse_standard(path.read_text(), name=name)
        optimal = entry.get("optimum") is not None
        if optimal:
            ref, kind = entry["optimum"], "optimum"
        elif entry.get("bounds"):
            ref, kind = entry["bounds"]["upper"], "upper bound"
        else:  # ta71-80: JSPLIB lists no bound; the trivial lower bound makes gaps conservative
            ref, kind = inst.trivial_lower_bound(), "trivial lower bound"
        out.append(Instance(inst.durations, inst.machines, name=name, reference=float(ref),
                            reference_is_optimal=optimal, meta={"family": _family(name), "reference": kind}))
    return out


def taillard_groups(instances: list[Instance]) -> dict[str, list[Instance]]:
    """Group Taillard instances by size, e.g. {'ta 15x15': [...], ...}."""
    groups: dict[str, list[Instance]] = {}
    for inst in instances:
        if inst.meta.get("family") == "ta":
            groups.setdefault(f"ta {inst.n_jobs}x{inst.n_machines}", []).append(inst)
    return groups
