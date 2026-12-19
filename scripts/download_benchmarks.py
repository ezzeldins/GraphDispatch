"""Download public JSSP benchmark instances from the JSPLIB mirror.

Usage: python scripts/download_benchmarks.py [--root data/benchmarks]
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graphdispatch.benchmarks import FAMILIES, _family  # noqa: E402

BASE = "https://raw.githubusercontent.com/tamy0612/JSPLIB/master"


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.read()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="data/benchmarks")
    args = ap.parse_args()
    root = Path(args.root)
    (root / "instances").mkdir(parents=True, exist_ok=True)

    meta_bytes = fetch(f"{BASE}/instances.json")
    (root / "instances.json").write_bytes(meta_bytes)
    names = [e["name"] for e in json.loads(meta_bytes) if _family(e["name"]) in FAMILIES]
    todo = [n for n in names if not (root / "instances" / n).exists()]

    def get(name: str) -> None:
        (root / "instances" / name).write_bytes(fetch(f"{BASE}/instances/{name}"))

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(get, todo))
    print(f"{len(names)} instances in {root} ({len(todo)} downloaded)")


if __name__ == "__main__":
    main()
