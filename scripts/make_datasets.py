"""Generate fixed validation/test sets with CP-SAT references, and expert data.

Seeds are fixed and disjoint from the training stream (which is seeded with
[run_seed, 0x5EED]), so train/val/test never share an instance generator.

Usage: python scripts/make_datasets.py [--quick]
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graphdispatch import cpsat  # noqa: E402
from graphdispatch.instance import generate_set, save_set  # noqa: E402

# name: (n_jobs, n_machines, count, seed, CP-SAT seconds per instance)
SETS = {
    "val_10x10": (10, 10, 100, 1001, 10),
    "test_10x10": (10, 10, 100, 2010, 10),
    "test_15x15": (15, 15, 50, 2015, 20),
    "test_20x20": (20, 20, 50, 2020, 20),
    # Job-heavy validation shapes (n/m = 2..5) for the job-heavy fine-tuning extension.
    "val_20x10": (20, 10, 16, 1210, 5),
    "val_30x10": (30, 10, 16, 1310, 5),
    "val_40x10": (40, 10, 16, 1410, 5),
    "val_50x10": (50, 10, 16, 1510, 5),
}
EXPERT = ("expert_10x10", 10, 10, 400, 3010, 10)


def with_references(instances, limit: float, workers: int, keep_starts: bool = False):
    out, starts, n_opt, t0 = [], [], 0, time.perf_counter()
    for inst in instances:
        r = cpsat.solve(inst, time_limit=limit, workers=workers)
        out.append(replace(inst, reference=r.makespan, reference_is_optimal=r.optimal))
        starts.append(r.start)
        n_opt += r.optimal
    print(f"  {len(out)} solved, {n_opt} proven optimal, {time.perf_counter() - t0:.0f}s", flush=True)
    return (out, np.stack(starts)) if keep_starts else out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data")
    ap.add_argument("--quick", action="store_true", help="tiny sets for smoke tests")
    ap.add_argument("--only", nargs="*", help="subset of set names to build")
    ap.add_argument("--workers", type=int, default=8, help="CP-SAT search workers per solve")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for name, (n, m, count, seed, limit) in SETS.items():
        if args.only and name not in args.only:
            continue
        if args.quick:
            count, limit = 8, 2
        print(f"{name}: {count} x {n}x{m}, CP-SAT {limit}s each", flush=True)
        insts = generate_set(n, m, count, seed, prefix=name)
        save_set(out / f"{name}.npz", with_references(insts, limit, args.workers))

    name, n, m, count, seed, limit = EXPERT
    if not args.only or name in args.only:
        if args.quick:
            count, limit = 16, 2
        print(f"{name}: {count} x {n}x{m} optimal schedules", flush=True)
        insts, starts = with_references(generate_set(n, m, count, seed, prefix=name), limit,
                                        args.workers, keep_starts=True)
        np.savez_compressed(out / f"{name}.npz", durations=np.stack([i.durations for i in insts]),
                            machines=np.stack([i.machines for i in insts]), starts=starts,
                            makespan=np.array([i.reference for i in insts]),
                            optimal=np.array([i.reference_is_optimal for i in insts]))


if __name__ == "__main__":
    main()
