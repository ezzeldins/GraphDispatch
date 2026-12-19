"""Evaluate rules, CP-SAT and trained policies; one shard per invocation.

Each call writes results/eval/<shard>.csv (one row per suite x instance x method x seed x mode).
Shards are independent so methods can be evaluated in parallel processes; scripts/summarize.py
merges them into results/eval_long.csv and results/summary.csv. A rerun of the same shard resumes:
complete (suite, method, seed, mode) blocks already in the file are kept and skipped (--fresh to redo).

Usage:
  python scripts/evaluate.py --shard rules --rules --cpsat
  python scripts/evaluate.py --shard gnn_bc_ppo --configs configs/gnn_bc_ppo.yaml --sample-suites 10x10 15x15
  python scripts/evaluate.py --shard ablations --configs configs/gnn_ppo.yaml --suites 10x10 15x15 20x20
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graphdispatch import cpsat  # noqa: E402
from graphdispatch.benchmarks import load_benchmarks, taillard_groups  # noqa: E402
from graphdispatch.evaluation import RunResult, references, run_dispatch_rule, run_policy  # noqa: E402
from graphdispatch.instance import load_set  # noqa: E402
from graphdispatch.model import load_policy  # noqa: E402
from graphdispatch.rules import RULES  # noqa: E402
from graphdispatch.schedule import verify  # noqa: E402

FIELDS = ["suite", "instance", "method", "seed", "mode", "makespan", "reference", "reference_optimal", "gap", "seconds"]


def all_suites(data: Path) -> dict[str, list]:
    out = {}
    for size in ("10x10", "15x15", "20x20"):
        path = data / f"test_{size}.npz"
        if path.exists():
            out[size] = load_set(path)
    if not (data / "benchmarks" / "instances.json").exists():
        print("note: public benchmarks not downloaded (scripts/download_benchmarks.py); skipping them")
        return out
    bench = load_benchmarks(root=data / "benchmarks")
    out.update(sorted(taillard_groups(bench).items(), key=lambda kv: kv[1][0].durations.size))
    out["OR-Lib classic"] = [i for i in bench if i.meta["family"] != "ta"]
    return out


def complete_blocks(path: Path, sizes: dict[str, int]) -> list[dict]:
    """Rows of an earlier run of this shard, restricted to blocks that cover their whole suite."""
    if not path.exists():
        return []
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    count: dict[tuple, int] = {}
    for r in rows:
        key = (r["suite"], r["method"], r["seed"], r["mode"])
        count[key] = count.get(key, 0) + 1
    return [r for r in rows if count[(r["suite"], r["method"], r["seed"], r["mode"])] == sizes.get(r["suite"])]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shard", required=True, help="output name: results/eval/<shard>.csv")
    ap.add_argument("--configs", nargs="*", default=[])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--suites", nargs="*", help="default: every suite")
    ap.add_argument("--sample-suites", nargs="*", default=[], help="suites that also get best-of-k sampling")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--rules", action="store_true", help="evaluate the dispatching rules")
    ap.add_argument("--cpsat", action="store_true", help="time CP-SAT on the 10x10 suite")
    ap.add_argument("--data", default="data")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--fresh", action="store_true", help="discard an existing shard instead of resuming")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    test = all_suites(Path(args.data))
    sizes = {k: len(v) for k, v in test.items()}
    if args.suites:
        missing = set(args.suites) - test.keys()
        if missing:
            raise SystemExit(f"unknown or missing suites: {sorted(missing)}")
        test = {k: v for k, v in test.items() if k in args.suites}
    out_dir = Path("results/eval")
    out_dir.mkdir(parents=True, exist_ok=True)

    policies = {}
    for cfg in args.configs:
        raw = yaml.safe_load(Path(cfg).read_text())
        for seed in args.seeds:
            ckpt = Path("checkpoints") / raw["name"] / f"seed{seed}" / "best.pt"
            if not ckpt.exists():
                raise FileNotFoundError(ckpt)
            policies[(raw["label"], seed)] = load_policy(ckpt)

    path = out_dir / f"{args.shard}.csv"
    kept = [] if args.fresh else complete_blocks(path, sizes)
    done = {(r["suite"], r["method"], int(r["seed"]), r["mode"]) for r in kept}
    if kept:
        print(f"[{args.shard}] resuming: {len(done)} complete blocks kept", flush=True)

    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(kept)
        fh.flush()

        def todo(suite: str, method: str, seed: int, mode: str) -> bool:
            return (suite, method, seed, mode) not in done

        def record(suite: str, insts, method: str, seed: int, mode: str, res: RunResult) -> None:
            # Every reported makespan comes from a schedule re-checked for precedence and machine overlap.
            for inst, start, ms in zip(insts, res.start, res.makespan):
                if abs(verify(inst, start) - ms) > 1e-6:
                    raise AssertionError(f"{method} produced an inconsistent schedule on {inst.name}")
            per_inst = res.seconds / len(insts)
            for inst, ms, ref in zip(insts, res.makespan, references(insts)):
                writer.writerow({"suite": suite, "instance": inst.name, "method": method, "seed": seed,
                                 "mode": mode, "makespan": ms, "reference": ref,
                                 "reference_optimal": inst.reference_is_optimal,
                                 "gap": 100 * (ms - ref) / ref, "seconds": per_inst})
            fh.flush()

        for suite, insts in test.items():
            print(f"[{args.shard}] {suite}: {len(insts)} instances", flush=True)
            if args.cpsat and suite == "10x10" and todo(suite, "CP-SAT (8 workers)", 0, "greedy"):
                sols = [cpsat.solve(i, time_limit=10) for i in insts]
                record(suite, insts, "CP-SAT (8 workers)", 0, "greedy",
                       RunResult(np.array([r.makespan for r in sols]), [r.start for r in sols],
                                 sum(r.seconds for r in sols)))
            if args.rules:
                for rule in RULES:
                    for seed in args.seeds if rule == "Random" else [0]:
                        if todo(suite, rule, seed, "greedy"):
                            record(suite, insts, rule, seed, "greedy", run_dispatch_rule(rule, insts, seed=seed))
            for (label, seed), model in policies.items():
                if todo(suite, label, seed, "greedy"):
                    record(suite, insts, label, seed, "greedy", run_policy(model, insts, greedy=True))
                mode = f"sample{args.samples}"
                if suite in args.sample_suites and todo(suite, label, seed, mode):
                    record(suite, insts, label, seed, mode,
                           run_policy(model, insts, greedy=False, samples=args.samples, seed=seed))
    print(f"[{args.shard}] wrote {out_dir / (args.shard + '.csv')}")


if __name__ == "__main__":
    main()
