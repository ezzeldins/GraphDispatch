"""Benchmark loader: references, missing bounds and excluded instances (no download needed)."""

import json

from graphdispatch.benchmarks import load_benchmarks, taillard_groups

TINY = "2 2\n0 3 1 2\n1 4 0 1\n"          # 2 jobs x 2 machines; jobs 5, 5; machines 4, 6 -> trivial LB 6
ZERO = "2 2\n0 0 1 2\n1 4 0 1\n"          # contains a zero-duration operation


def _write(root, entries):
    (root / "instances").mkdir()
    for name, text, *_ in entries:
        (root / "instances" / name).write_text(text)
    meta = [{"name": n, "optimum": opt, "bounds": b} for n, _, opt, b in entries]
    (root / "instances.json").write_text(json.dumps(meta))


def test_reference_kinds(tmp_path):
    _write(tmp_path, [
        ("ft01", TINY, 7, {"lower": 7, "upper": 7}),
        ("la01", TINY, None, {"lower": 5, "upper": 9}),
        ("ta01", TINY, None, None),
        ("orb07", ZERO, 10, {"lower": 10, "upper": 10}),
    ])
    insts = {i.name: i for i in load_benchmarks(root=tmp_path)}
    assert "orb07" not in insts                                   # excluded, not silently altered
    assert insts["ft01"].reference == 7 and insts["ft01"].reference_is_optimal
    assert insts["la01"].reference == 9 and not insts["la01"].reference_is_optimal
    assert insts["ta01"].reference == 6 and insts["ta01"].meta["reference"] == "trivial lower bound"
    assert list(taillard_groups(list(insts.values()))) == ["ta 2x2"]
