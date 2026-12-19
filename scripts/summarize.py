"""Merge evaluation shards into results/eval_long.csv and results/summary.csv.

summary.csv: per (suite, method, mode) the mean over seeds of the per-seed mean gap,
the std across seeds, and the mean batched wall-clock per instance.

Usage: python scripts/summarize.py
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

RES = Path("results")


def main() -> None:
    rows: list[dict] = []
    for shard in sorted((RES / "eval").glob("*.csv")):
        with open(shard) as fh:
            rows.extend(csv.DictReader(fh))
    if not rows:
        raise SystemExit("no shards in results/eval/")
    keys = [(r["suite"], r["instance"], r["method"], r["seed"], r["mode"]) for r in rows]
    if len(set(keys)) != len(keys):
        dup = next(k for k in keys if keys.count(k) > 1)
        raise SystemExit(f"duplicate evaluation row across shards, e.g. {dup}; remove the stale shard")
    with open(RES / "eval_long.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    per_seed: dict[tuple, list[float]] = defaultdict(list)
    secs: dict[tuple, list[float]] = defaultdict(list)
    for r in rows:
        per_seed[(r["suite"], r["method"], r["mode"], r["seed"])].append(float(r["gap"]))
        secs[(r["suite"], r["method"], r["mode"])].append(float(r["seconds"]))
    agg: dict[tuple, list[float]] = defaultdict(list)
    for (suite, method, mode, _seed), gaps in per_seed.items():
        agg[(suite, method, mode)].append(float(np.mean(gaps)))
    with open(RES / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["suite", "method", "mode", "n_seeds", "gap_mean", "gap_std", "seconds_per_instance"])
        for (suite, method, mode), g in agg.items():
            w.writerow([suite, method, mode, len(g), f"{np.mean(g):.3f}", f"{np.std(g):.3f}",
                        f"{np.mean(secs[(suite, method, mode)]):.5f}"])
    print(f"merged {len(rows)} rows from {len(list((RES / 'eval').glob('*.csv')))} shards")


if __name__ == "__main__":
    main()
