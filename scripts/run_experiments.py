"""Train every (config, seed) pair, several single-threaded runs in parallel.

Finished runs (summary.json present) are skipped, so the script is resumable. Runs are started in
the order given. A PPO run whose init_checkpoint comes from a run that is still training waits for
that run to finish, so it never fine-tunes an intermediate warm start.

Usage: python scripts/run_experiments.py --configs configs/*.yaml --seeds 0 1 2 3 4 --jobs 6
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEPENDENCY_TIMEOUT_S = 3 * 3600


def wait_for_warm_start(raw: dict, seed: int) -> str | None:
    """Block until the run that produces init_checkpoint has finished; return an error or None."""
    init = (raw.get("ppo") or {}).get("init_checkpoint")
    if not init:
        return None
    ckpt = ROOT / init.format(seed=seed)
    deadline = time.monotonic() + DEPENDENCY_TIMEOUT_S
    while not (ckpt.parent / "summary.json").exists():
        if not ckpt.exists() or time.monotonic() > deadline:
            return f"warm start {ckpt.relative_to(ROOT)} is not being produced (train its config first)"
        time.sleep(15)
    return None


def run(cfg: str, seed: int, force: bool) -> str:
    raw = yaml.safe_load(Path(cfg).read_text())
    name = raw["name"]
    out = ROOT / "checkpoints" / name / f"seed{seed}"
    if (out / "summary.json").exists() and not force:
        return f"skip  {name} seed{seed}"
    if err := wait_for_warm_start(raw, seed):
        return f"FAIL  {name} seed{seed}: {err}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with open(out / "stdout.log", "w") as log:
        code = subprocess.call([sys.executable, str(ROOT / "scripts/train.py"), "--config", cfg,
                                "--seed", str(seed)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    status = "done " if code == 0 else f"FAIL({code})"
    return f"{status} {name} seed{seed} in {time.perf_counter() - t0:.0f}s"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    jobs = [(c, s) for c in args.configs for s in args.seeds]
    with ThreadPoolExecutor(args.jobs) as pool:
        for msg in pool.map(lambda cs: run(*cs, args.force), jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
