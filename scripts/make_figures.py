"""Build every figure and table used in the report and slides from results/ CSVs.

Usage: python scripts/make_figures.py  (writes figures/*.png and results/tables.md)
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graphdispatch.env import JobShopEnv  # noqa: E402
from graphdispatch.evaluation import run_dispatch_rule, run_policy  # noqa: E402
from graphdispatch.instance import generate_set, load_set  # noqa: E402
from graphdispatch.model import load_policy  # noqa: E402

FIG = Path("figures")
RES = Path("results")

# Validated categorical palette (fixed order; colour follows the method, never its rank).
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRAY, INK, INK2, GRID = "#9c9c9c", "#191919", "#666666", "#e6e6e6"
OURS = "GNN-BC+PPO (ours)"
RULE_NAMES = ("FDD/MWKR", "MWKR", "MOR", "FIFO", "SPT", "Random")
# Follow-up experiments reported in their own section, kept out of the main study's tables.
JOBHEAVY_CFG = "gnn_bc_ppo_jobheavy"
CONTROL_CFG = "gnn_bc_ppo_more10x10"  # same extra PPO budget on 10x10: separates "job-heavy" from "more training"
EXTENSIONS = {JOBHEAVY_CFG, CONTROL_CFG}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRAY, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "lines.linewidth": 2,
})


def read_csv(path: Path) -> list[dict]:
    with open(path) as fh:
        return list(csv.DictReader(fh))


def labels_by_name() -> dict[str, str]:
    return {yaml.safe_load(p.read_text())["name"]: yaml.safe_load(p.read_text())["label"]
            for p in Path("configs").glob("*.yaml")}


def method_colors(methods: list[str]) -> dict[str, str]:
    return {m: SLOTS[k % len(SLOTS)] for k, m in enumerate(methods)}


# ----------------------------------------------------------------- learning
SHORT = {"gnn_bc_ppo": "ours (GNN)", "mlp_bc_ppo": "no message passing", "gnn_bc_ppo_jobonly": "w/o machine arcs",
         "gnn_bc_ppo_gae": "critic + GAE", "gnn_ppo": "from scratch"}


def fig_learning_curves(out: str = "learning_curves.png", slide: bool = False) -> None:
    """Report version (full labels) or slide version (short labels, larger text, one legend column)."""
    names = SHORT if slide else labels_by_name()
    fs = 11 if slide else 8
    fig, ax = plt.subplots(figsize=(4.8, 3.4) if slide else (6.4, 3.6))
    order = ["gnn_bc_ppo", "mlp_bc_ppo", "gnn_bc_ppo_jobonly", "gnn_bc_ppo_gae", "gnn_ppo"]
    colors = method_colors(order)
    warm_max, scratch_start = 0.0, None
    for name in order:
        runs = sorted(Path("checkpoints", name).glob("seed*/train_log.csv"))
        curves = []
        for r in runs:
            rows = [x for x in read_csv(r) if x["val_gap"]]
            curves.append([(int(x["episodes"]), float(x["val_gap"])) for x in rows])
        if not curves:
            continue
        L = min(len(c) for c in curves)
        x = np.array([p[0] for p in curves[0][:L]])
        y = np.array([[p[1] for p in c[:L]] for c in curves])
        mu, sd = y.mean(0), y.std(0)
        label = names[name] if slide else f"{names[name]} (n={len(curves)})"
        if name == "gnn_ppo":
            label += f" (starts at {mu[0]:.0f}%)" if slide else f", starts at {mu[0]:.0f}% (off scale)"
        ax.plot(x, mu, color=colors[name], label=label)
        ax.fill_between(x, mu - sd, mu + sd, color=colors[name], alpha=0.15, linewidth=0)
        if name == "gnn_ppo":
            scratch_start = (x[0], mu[0])
        else:
            warm_max = max(warm_max, float((mu + sd).max()))
    if scratch_start is not None and warm_max:
        ax.set_ylim(top=max(warm_max + 2, 26.0))  # keep the warm-started band readable
    ax.set_xlabel("training episodes (10x10)")
    ax.set_ylabel("validation gap to optimum (%)")
    ax.legend(fontsize=fs, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
    if slide:
        ax.tick_params(labelsize=fs)
        ax.xaxis.label.set_size(fs)
        ax.yaxis.label.set_size(fs)
    title = "PPO learning curves (mean ± std, 5 seeds)" if slide else "PPO learning curves (mean ± std over seeds)"
    ax.set_title(title, loc="left", fontsize=fs + 1 if slide else 10, color=INK)
    fig.savefig(FIG / out)
    plt.close(fig)


# ------------------------------------------------------------ main results
def summary() -> dict[tuple[str, str, str], tuple[float, float, int, float]]:
    out = {}
    for r in read_csv(RES / "summary.csv"):
        out[(r["suite"], r["method"], r["mode"])] = (float(r["gap_mean"]), float(r["gap_std"]),
                                                    int(r["n_seeds"]), float(r["seconds_per_instance"]))
    return out


def fig_main_bars(S, methods: list[tuple[str, str]], suite: str = "10x10") -> None:
    rows = [(f"{m}" + (" [best of 32]" if mode != "greedy" else ""), *S[(suite, m, mode)][:2])
            for m, mode in methods if (suite, m, mode) in S]
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(6.4, 0.34 * len(rows) + 0.8))
    y = np.arange(len(rows))
    colors = [SLOTS[0] if r[0].startswith(OURS) else GRAY for r in rows]
    ax.barh(y, [r[1] for r in rows], xerr=[r[2] for r in rows], color=colors, height=0.62,
            error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2})
    for yi, r in zip(y, rows):
        ax.text(r[1] + r[2] + 0.4, yi, f"{r[1]:.1f}%", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=8)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"optimality gap on {suite} test set (%), lower is better")
    fig.savefig(FIG / f"main_{suite.replace(' ', '_')}.png")
    plt.close(fig)


def fig_generalization(S, methods: list[str], suites: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    colors = method_colors(methods)
    x = np.arange(len(suites))
    for m in methods:
        pts = [(k, S[(s, m, "greedy")][0], S[(s, m, "greedy")][1]) for k, s in enumerate(suites)
               if (s, m, "greedy") in S]
        if not pts:
            continue
        xs, ys, sds = map(np.array, zip(*pts))
        ax.plot(xs, ys, marker="o", markersize=5, color=colors[m], label=m)
        if sds.any():
            ax.fill_between(xs, ys - sds, ys + sds, color=colors[m], alpha=0.12, linewidth=0)
    ax.set_xticks(x, suites, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("gap to reference (%)")
    ax.axvline(0.5, color=GRAY, lw=1, ls=":")
    ax.text(0.55, ax.get_ylim()[0], " trained on 10x10 | unseen sizes", fontsize=7, color=INK2, va="bottom")
    ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.26), frameon=False)
    ax.set_title("Size generalisation (greedy decoding; trained on 10x10 only)", loc="left",
                 fontsize=10, color=INK)
    fig.savefig(FIG / "generalization.png")
    plt.close(fig)


def fig_runtime_tradeoff(S, methods: list[tuple[str, str]], suite: str = "10x10") -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    rules = [m for m, mode in methods if m in RULE_NAMES and (suite, m, mode) in S]
    best_rule = min(rules, key=lambda m: S[(suite, m, "greedy")][0]) if rules else None
    # (label, text offset in points, horizontal alignment) for the points the report discusses
    named = {(OURS, "greedy"): ("ours (greedy)", (-7, 6), "right"),
             (OURS, "sample32"): ("ours, best of 32", (-7, 6), "right"),
             ("MLP-BC+PPO (no message passing)", "greedy"): ("MLP-BC+PPO", (7, 3), "left"),
             ("MLP-BC (imitation only)", "greedy"): ("MLP-BC", (7, -10), "left"),
             ("CP-SAT (8 workers)", "greedy"): ("CP-SAT (optimal)", (-7, 6), "right"),
             ("SPT", "greedy"): ("SPT", (6, 0), "left"), ("Random", "greedy"): ("Random", (6, 0), "left")}
    if best_rule:
        named[(best_rule, "greedy")] = (f"{best_rule} (best rule)", (6, -2), "left")
    for m, mode in methods:
        if (suite, m, mode) not in S:
            continue
        g, _, _, sec = S[(suite, m, mode)]
        ours = m == OURS
        ax.scatter(sec * 1e3, g, s=64 if ours else 34, color=SLOTS[0] if ours else GRAY,
                   edgecolor="white", linewidth=1.5, zorder=3 if ours else 2)
        if (m, mode) in named:
            tag, off, ha = named[(m, mode)]
            ax.annotate(tag, (sec * 1e3, g), xytext=off, textcoords="offset points", fontsize=7.5,
                        color=INK, ha=ha, va="center")
    ax.set_xscale("log")
    ax.margins(x=0.12)
    ax.set_xlabel("wall-clock per instance (ms, batched, log scale)")
    ax.set_ylabel("gap to optimum (%)")
    ax.set_title(f"Quality vs. runtime on {suite} (unlabelled: other rules and ablations)", loc="left",
                 fontsize=10, color=INK)
    fig.savefig(FIG / "runtime_tradeoff.png")
    plt.close(fig)


# -------------------------------------------------------------- robustness
def fig_robustness(methods: list[str]) -> None:
    rows = read_csv(RES / "robust_noise.csv")
    agg = defaultdict(lambda: defaultdict(list))  # method -> delta -> per-seed means
    tmp = defaultdict(list)
    for r in rows:
        tmp[(r["method"], float(r["delta"]), r["seed"])].append(float(r["gap"]))
    for (m, d, _), g in tmp.items():
        agg[m][d].append(np.mean(g))
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    colors = method_colors(methods)
    for m in methods:
        if m not in agg:
            continue
        ds = sorted(agg[m])
        mu = np.array([np.mean(agg[m][d]) for d in ds])
        sd = np.array([np.std(agg[m][d]) for d in ds])
        ax.plot([100 * d for d in ds], mu, marker="o", markersize=5, color=colors[m], label=m)
        if sd.any():
            ax.fill_between([100 * d for d in ds], mu - sd, mu + sd, color=colors[m], alpha=0.12, lw=0)
    ax.set_xlabel("duration estimate error ±δ (%)")
    ax.set_ylabel("realised gap to true optimum (%)")
    ax.set_title("Planning with noisy durations", loc="left", fontsize=10, color=INK)
    ax.legend(fontsize=7)

    ax = axes[1]
    rows = read_csv(RES / "robust_downtime.csv")
    tmp = defaultdict(list)
    for r in rows:
        tmp[(r["method"], r["seed"])].append(float(r["gap"]))
    per = defaultdict(list)
    for (m, _), g in tmp.items():
        per[m].append(np.mean(g))
    items = sorted(((m, np.mean(v), np.std(v)) for m, v in per.items() if m in methods), key=lambda t: t[1])
    y = np.arange(len(items))
    ax.barh(y, [i[1] for i in items], xerr=[i[2] for i in items], height=0.6,
            color=[SLOTS[0] if i[0] == OURS else GRAY for i in items],
            error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2})
    for yi, it in zip(y, items):
        ax.text(it[1] + it[2] + 0.3, yi, f"{it[1]:.1f}%", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [i[0] for i in items], fontsize=8)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("gap to CP-SAT with downtime (%)")
    ax.set_title("Unseen machine downtime", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "robustness.png")
    plt.close(fig)


# ------------------------------------------------------------ illustrations
def fig_gantt() -> None:
    test = load_set("data/test_10x10.npz")[:1]
    ckpt = Path("checkpoints/gnn_bc_ppo/seed0/best.pt")
    from graphdispatch import cpsat
    sched = {"FDD/MWKR": run_dispatch_rule("FDD/MWKR", test).start[0]}
    if ckpt.exists():
        sched[OURS] = run_policy(load_policy(ckpt), test).start[0]
    sched["CP-SAT optimum"] = cpsat.solve(test[0], time_limit=10).start
    inst = test[0]
    cmap = plt.get_cmap("tab20")
    fig, axes = plt.subplots(len(sched), 1, figsize=(8, 1.9 * len(sched)), sharex=True)
    for ax, (title, st) in zip(np.atleast_1d(axes), sched.items()):
        end = st + inst.durations
        for j in range(inst.n_jobs):
            for i in range(inst.n_machines):
                ax.barh(inst.machines[j, i], inst.durations[j, i], left=st[j, i], color=cmap(j % 20),
                        edgecolor="white", linewidth=0.6, height=0.8)
        ax.set_yticks(range(inst.n_machines), [f"M{k}" for k in range(inst.n_machines)], fontsize=6)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{title}: makespan {end.max():.0f}", loc="left", fontsize=9, color=INK)
    np.atleast_1d(axes)[-1].set_xlabel("time (colour = job)")
    fig.tight_layout()
    fig.savefig(FIG / "gantt.png")
    plt.close(fig)


def fig_disjunctive_graph() -> None:
    """3x3 instance mid-episode: conjunctive arcs, machine arcs, scheduled nodes, candidates."""
    inst = generate_set(3, 3, 1, seed=4)[0]
    env = JobShopEnv([inst])
    for a in (0, 1, 0, 2):
        env.step(np.array([a]))
    n, m = inst.shape
    pos = {j * m + i: (i * 2.2, -j * 1.4) for j in range(n) for i in range(m)}
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.axis("off")
    mcols = [SLOTS[0], SLOTS[1], SLOTS[2]]

    def arrow(a, b, color, style="-", rad=0.0):
        ax.annotate("", xy=pos[b], xytext=pos[a], arrowprops=dict(
            arrowstyle="-|>", color=color, lw=1.6, ls=style, shrinkA=21, shrinkB=21,
            connectionstyle=f"arc3,rad={rad}"))

    for j in range(n):
        for i in range(m - 1):
            arrow(j * m + i, j * m + i + 1, INK2)
    for b in range(env.N):
        s = env.mach_succ[0, b]
        if s < env.N:
            arrow(b, s, mcols[inst.machines.ravel()[b]], "--", rad=0.25)
    sched = ~np.isnan(env.end[0].ravel())
    cand = set(env.observe().candidates[0][env.mask[0]])
    for node, (x, y) in pos.items():
        j, i = divmod(node, m)
        k = inst.machines[j, i]
        face = mcols[k] if sched[node] else "white"
        ax.scatter(x, y, s=1500, color=face, edgecolor=mcols[k], linewidth=3.2 if node in cand else 1.2,
                   zorder=3)
        ax.text(x, y, f"O{j}{i}\nM{k}, p={inst.durations[j, i]}", ha="center", va="center", fontsize=6,
                color="white" if sched[node] else INK, zorder=4)
    for j in range(n):
        ax.text(-1.0, -j * 1.4, f"Job {j}", ha="right", va="center", fontsize=8, color=INK)
    ax.plot([], [], color=INK2, label="job precedence (fixed)")
    ax.plot([], [], color=GRAY, ls="--", label="machine order (added when scheduled)")
    ax.scatter([], [], s=60, color=GRAY, label="scheduled (fill = machine)")
    ax.scatter([], [], s=60, color="white", edgecolor=GRAY, linewidth=2.5, label="candidate (thick ring)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7)
    ax.set_ylim(-3.4, 0.6)
    ax.set_xlim(-1.8, 5.0)
    fig.savefig(FIG / "disjunctive_graph.png")
    plt.close(fig)


# ------------------------------------------------------------------ tables
def write_tables(S, methods: list[tuple[str, str]], suites: list[str]) -> None:
    lines = ["| Method | " + " | ".join(suites) + " |", "|---|" + "---|" * len(suites)]
    for m, mode in methods:
        cells = []
        for s in suites:
            v = S.get((s, m, mode))
            cells.append("-" if v is None else (f"{v[0]:.2f} ± {v[1]:.2f}" if v[2] > 1 else f"{v[0]:.2f}"))
        tag = m + (" [best of 32]" if mode != "greedy" else "")
        lines.append(f"| {tag} | " + " | ".join(cells) + " |")
    lines += ["", "| Method | ms / instance (10x10) |", "|---|---|"]
    for m, mode in methods:
        v = S.get(("10x10", m, mode))
        if v:
            lines.append(f"| {m}{' [best of 32]' if mode != 'greedy' else ''} | {1e3 * v[3]:.2f} |")
    (RES / "tables.md").write_text("\n".join(lines) + "\n")


def bootstrap_diff(a: np.ndarray, b: np.ndarray, n: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Mean paired difference a-b with a 95% percentile bootstrap CI over instances."""
    rng = np.random.default_rng(seed)
    d = a - b
    boots = d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


@lru_cache(maxsize=1)
def _gaps_by_block() -> dict[tuple[str, str, str], dict[str, list[float]]]:
    """eval_long.csv indexed once: (suite, method, mode) -> instance -> gaps over seeds."""
    idx: dict = defaultdict(lambda: defaultdict(list))
    for r in read_csv(RES / "eval_long.csv"):
        idx[(r["suite"], r["method"], r["mode"])][r["instance"]].append(float(r["gap"]))
    return idx


def per_instance_gaps(suite: str, method: str, mode: str = "greedy") -> np.ndarray:
    """Seed-averaged gap per instance, ordered by instance name."""
    acc = _gaps_by_block().get((suite, method, mode), {})
    return np.array([np.mean(acc[k]) for k in sorted(acc)])


def training_stats(names: set[str] | None = None) -> list[dict]:
    """Per-config training summary; default: every config of the main study (no extensions)."""
    out = []
    for p in sorted(Path("configs").glob("*.yaml")):
        raw = yaml.safe_load(p.read_text())
        if (raw["name"] not in names) if names is not None else (raw["name"] in EXTENSIONS):
            continue
        sums = [json.loads(f.read_text()) for f in sorted(Path("checkpoints", raw["name"]).glob("seed*/summary.json"))]
        if not sums:
            continue
        best_gaps, best_acc = [], []
        for f in sorted(Path("checkpoints", raw["name"]).glob("seed*/train_log.csv")):
            logged = [x for x in read_csv(f) if x["val_gap"]]
            best = min(logged, key=lambda x: float(x["val_gap"]))
            best_gaps.append(float(best["val_gap"]))
            if "accuracy" in best:  # BC: training-set imitation accuracy at the selected epoch
                best_acc.append(float(best["accuracy"]))
        out.append({"name": raw["name"], "label": raw["label"], "algo": raw["algo"], "n_seeds": len(sums),
                    "minutes_mean": float(np.mean([s["train_seconds"] for s in sums]) / 60),
                    "minutes_std": float(np.std([s["train_seconds"] for s in sums]) / 60),
                    "best_val_gap_mean": float(np.mean(best_gaps)), "best_val_gap_std": float(np.std(best_gaps)),
                    "best_step_mean": float(np.mean([s.get("best_iter", s.get("best_epoch", 0)) for s in sums])),
                    "accuracy_mean": float(np.mean(best_acc)) if best_acc else None,
                    # PPO runs whose selected checkpoint is the unmodified warm start (iteration 0)
                    "kept_init": sum(s.get("best_iter", -1) == 0 for s in sums)})
    return out


def device_benchmark(path: Path = RES / "bench_device.txt") -> dict | None:
    """Update throughput (M nodes/s) per size from scripts/bench_device.py output: CPU (best thread
    count) vs MPS. Only the first block (default node budget) is used."""
    if not path.exists():
        return None
    cpu: dict[str, float] = {}
    mps: dict[str, float] = {}
    for line in path.read_text().splitlines():
        if line.startswith("node budget"):
            break
        parts = line.replace("|", " ").split()
        if len(parts) >= 6 and "x" in parts[0] and parts[1] in ("cpu", "mps"):
            size, rate = parts[0], float(parts[-1])
            if parts[1] == "mps":
                mps[size] = rate
            else:
                cpu[size] = max(cpu.get(size, 0.0), rate)
    sizes = [k for k in cpu if k in mps]
    if not sizes:
        return None
    return {"sizes": sizes, "cpu": [cpu[k] for k in sizes], "mps": [mps[k] for k in sizes]}


def export_report_data(S, methods: list[tuple[str, str]], suites: list[str], jobheavy: dict | None) -> None:
    data: dict = {"suites": suites, "main": [], "training": training_stats()}
    if bench := device_benchmark():
        data["device_bench"] = bench
    if jobheavy:
        data["jobheavy"] = jobheavy
    for m, mode in methods:
        cells = {s: S[(s, m, mode)][:3] for s in suites if (s, m, mode) in S}
        if cells:
            ms = {s: S[(s, m, mode)][3] * 1e3 for s in cells}
            data["main"].append({"method": m, "mode": mode, "cells": cells, "ms": ms,
                                 "ms_10x10": ms.get("10x10")})
    if ("10x10", "CP-SAT (8 workers)", "greedy") in S:
        data["cpsat_ms_10x10"] = S[("10x10", "CP-SAT (8 workers)", "greedy")][3] * 1e3
    ours = per_instance_gaps("10x10", OURS)
    comps = {}
    for other, mode in [("GNN-BC (imitation only)", "greedy"), ("MLP-BC+PPO (no message passing)", "greedy"),
                        ("MLP-BC (imitation only)", "greedy"), ("GNN-BC w/o machine arcs", "greedy"),
                        ("GNN-BC+PPO w/o machine arcs", "greedy"), ("GNN-BC+PPO w/ critic+GAE", "greedy"),
                        ("GNN-PPO from scratch", "greedy"), ("FDD/MWKR", "greedy"), ("MWKR", "greedy")]:
        b = per_instance_gaps("10x10", other, mode)
        if len(b) == len(ours) and len(b):
            comps[other] = bootstrap_diff(ours, b)
    data["paired_10x10"] = comps
    if (RES / "robust_noise.csv").exists():
        tmp = defaultdict(list)
        for r in read_csv(RES / "robust_noise.csv"):
            tmp[(r["method"], r["delta"], r["seed"])].append(float(r["gap"]))
        noise = defaultdict(dict)
        per = defaultdict(list)
        for (m, d, _), g in tmp.items():
            per[(m, d)].append(np.mean(g))
        for (m, d), v in per.items():
            noise[m][d] = (float(np.mean(v)), float(np.std(v)), len(v))
        data["noise"] = noise
        tmp = defaultdict(list)
        for r in read_csv(RES / "robust_downtime.csv"):
            tmp[(r["method"], r["seed"])].append(float(r["gap"]))
        per = defaultdict(list)
        for (m, _), g in tmp.items():
            per[m].append(np.mean(g))
        data["downtime"] = {m: (float(np.mean(v)), float(np.std(v)), len(v)) for m, v in per.items()}
    (RES / "report_data.json").write_text(json.dumps(data, indent=1, allow_nan=False))  # strict JSON for Node


# ------------------------------------------------- extension: job-heavy fine-tuning
def suite_ratio(suite: str) -> float | None:
    """Jobs per machine of a test group ('ta 50x15' -> 3.33); None for mixed-shape groups."""
    shape = suite.split()[-1]
    if "x" not in shape:
        return None
    n, m = map(int, shape.split("x"))
    return n / m


def jobheavy_analysis(S, suites: list[str]) -> dict | None:
    """The proposed policy before and after job-heavy fine-tuning, with the best rule per group."""
    labels = labels_by_name()
    label, control = labels.get(JOBHEAVY_CFG), labels.get(CONTROL_CFG)
    if not label or not any(k[1] == label for k in S):
        return None
    rows = []
    for s in suites:
        if (s, label, "greedy") not in S or (s, OURS, "greedy") not in S:
            continue
        rules = [r for r in RULE_NAMES if (s, r, "greedy") in S]
        best_rule = min(rules, key=lambda r: S[(s, r, "greedy")][0])
        after, before, rule = (per_instance_gaps(s, m) for m in (label, OURS, best_rule))
        if not (len(after) == len(before) == len(rule)):
            raise ValueError(f"{s}: instance sets differ between methods")
        row = {"suite": s, "ratio": suite_ratio(s), "n_instances": len(after),
               "before": S[(s, OURS, "greedy")][:2], "after": S[(s, label, "greedy")][:2],
               "best_rule": best_rule, "rule": S[(s, best_rule, "greedy")][0],
               "after_minus_before": bootstrap_diff(after, before),
               "after_minus_rule": bootstrap_diff(after, rule),
               "before_minus_rule": bootstrap_diff(before, rule),
               "control": None, "control_minus_before": None, "after_minus_control": None}
        if control and (s, control, "greedy") in S:
            ctrl = per_instance_gaps(s, control)
            row.update(control=S[(s, control, "greedy")][:2], control_minus_before=bootstrap_diff(ctrl, before),
                       after_minus_control=bootstrap_diff(after, ctrl))
        rows.append(row)
    raw = yaml.safe_load(Path("configs", f"{JOBHEAVY_CFG}.yaml").read_text())
    val = [i for path in raw["val_set"] for i in load_set(path)]
    train = training_stats({JOBHEAVY_CFG})
    ctrl_train = training_stats({CONTROL_CFG})
    return {"label": label, "control_label": control if any(r["control"] for r in rows) else None,
            "rows": rows, "training": train[0] if train else None,
            "control_training": ctrl_train[0] if ctrl_train else None,
            "val_instances": len(val), "val_optimal": sum(i.reference_is_optimal for i in val),
            **val_gaps(JOBHEAVY_CFG, ""), **val_gaps(CONTROL_CFG, "control_")}


def val_gaps(name: str, prefix: str) -> dict:
    """Validation gap of the warm start (iteration 0) and of the selected checkpoint, mean and std over seeds."""
    init, best = [], []
    for f in sorted(Path("checkpoints", name).glob("seed*/train_log.csv")):
        logged = [float(x["val_gap"]) for x in read_csv(f) if x["val_gap"]]
        init.append(logged[0])
        best.append(min(logged))
    ms = lambda v: (float(np.mean(v)), float(np.std(v))) if v else None
    return {f"{prefix}val_gap_init": ms(init), f"{prefix}val_gap_best": ms(best)}


SLIDE_GROUPS = ("10x10", "ta 30x15", "ta 30x20", "ta 50x15", "ta 50x20", "ta 100x20")


def fig_jobheavy(jh: dict, out: str = "jobheavy.png", slide: bool = False) -> None:
    """Gap per test group before/after job-heavy fine-tuning; the best rule of each group as a dash.
    The slide version shows only the training size and the five largest Taillard groups."""
    rows = [r for r in jh["rows"] if r["suite"] in SLIDE_GROUPS] if slide else jh["rows"]
    fs = 11 if slide else 7
    fig, ax = plt.subplots(figsize=(6.4, 4.0) if slide else (8.6, 3.6))
    x = np.arange(len(rows))
    lost = [k for k, r in enumerate(rows) if r["before_minus_rule"][1] > 0]  # rule significantly better
    for k in lost:
        ax.axvspan(k - 0.45, k + 0.45, color=GRID, alpha=0.7, linewidth=0, zorder=0)
    before = np.array([r["before"] for r in rows])
    after = np.array([r["after"] for r in rows])
    for k in x:
        ax.plot([k - 0.12, k + 0.12], [before[k, 0], after[k, 0]], color=GRAY, lw=1, zorder=1)
    h_before = ax.errorbar(x - 0.12, before[:, 0], yerr=before[:, 1], fmt="o", ms=6, color=SLOTS[0],
                           elinewidth=1, capsize=2, zorder=3)
    h_after = ax.errorbar(x + 0.12, after[:, 0], yerr=after[:, 1], fmt="o", ms=6, color=SLOTS[1],
                          elinewidth=1, capsize=2, zorder=3)
    (h_rule,) = ax.plot(x, [r["rule"] for r in rows], ls="none", marker="_", ms=16, mew=2.5, color=INK2, zorder=2)
    if lost:
        ax.text(np.mean(lost), ax.get_ylim()[1], "10x10 policy lost\nto the best rule" if slide
                else "10x10 policy lost to the best rule", ha="center", va="bottom", fontsize=fs - 1, color=INK2)
    labels = [r["suite"].replace("OR-Lib classic", "OR-Lib") + "\n" + (f"{r['ratio']:.1f}" if r["ratio"] else "mixed")
              for r in rows]
    ax.set_xticks(x, labels, fontsize=fs)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("test group (second line: jobs per machine)", fontsize=fs if slide else fs + 1)
    ax.set_ylabel("gap to reference (%)", fontsize=fs + 1)
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.legend([h_before, h_after, h_rule], ["ours, trained on 10x10", "+ job-heavy PPO fine-tune",
                                             "best rule of the group"],
              fontsize=fs if slide else fs + 1, ncol=2 if slide else 3, loc="upper center",
              bbox_to_anchor=(0.5, -0.3 if slide else -0.24), frameon=False)
    if not slide:
        ax.set_title("Job-heavy fine-tuning (greedy decoding, mean ± std over 5 seeds)", loc="left",
                     fontsize=fs + 3, color=INK, pad=14)
    fig.savefig(FIG / out)
    plt.close(fig)


def write_jobheavy_table(jh: dict) -> None:
    ci = lambda d: f"{d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]"
    lines = ["", f"## Extension: {jh['label']}", "",
             "| Group | jobs/machine | ours (10x10) | + job-heavy fine-tune | after - before (95% CI) "
             "| best rule | after - rule (95% CI) |", "|---|---|---|---|---|---|---|"]
    for r in jh["rows"]:
        ratio = f"{r['ratio']:.2g}" if r["ratio"] else "mixed"
        lines.append(f"| {r['suite']} | {ratio} | {r['before'][0]:.2f} ± {r['before'][1]:.2f} "
                     f"| {r['after'][0]:.2f} ± {r['after'][1]:.2f} | {ci(r['after_minus_before'])} "
                     f"| {r['best_rule']} {r['rule']:.2f} | {ci(r['after_minus_rule'])} |")
    if jh["val_gap_init"]:
        lines += ["", f"Job-heavy validation gap: warm start {jh['val_gap_init'][0]:.2f} ± {jh['val_gap_init'][1]:.2f}"
                  f" -> selected checkpoint {jh['val_gap_best'][0]:.2f} ± {jh['val_gap_best'][1]:.2f}"]
    if jh["control_label"]:
        lines += ["", f"Control: {jh['control_label']}", "",
                  "| Group | control | control - before (95% CI) | job-heavy - control (95% CI) |", "|---|---|---|---|"]
        for r in jh["rows"]:
            if r["control"]:
                lines.append(f"| {r['suite']} | {r['control'][0]:.2f} ± {r['control'][1]:.2f} "
                             f"| {ci(r['control_minus_before'])} | {ci(r['after_minus_control'])} |")
        if jh["control_val_gap_best"]:
            lines += ["", f"Control job-heavy validation gap: selected checkpoint {jh['control_val_gap_best'][0]:.2f}"
                      f" ± {jh['control_val_gap_best'][1]:.2f}"]
    with open(RES / "tables.md", "a") as fh:
        fh.write("\n".join(lines) + "\n")


def main() -> None:
    FIG.mkdir(exist_ok=True)
    fig_disjunctive_graph()
    if any(Path("checkpoints").glob("*/seed*/train_log.csv")):
        fig_learning_curves()
        fig_learning_curves("learning_curves_slide.png", slide=True)
    if (RES / "summary.csv").exists():
        S = summary()
        learned = [OURS, "GNN-BC (imitation only)", "MLP-BC+PPO (no message passing)", "MLP-BC (imitation only)",
                   "GNN-BC+PPO w/o machine arcs", "GNN-BC w/o machine arcs", "GNN-BC+PPO w/ critic+GAE",
                   "GNN-PPO from scratch"]
        rules = ["FDD/MWKR", "MWKR", "MOR", "FIFO", "SPT", "Random"]
        sampled = [(OURS, "sample32"), ("GNN-BC (imitation only)", "sample32"),
                   ("MLP-BC+PPO (no message passing)", "sample32")]
        table_methods = ([(m, "greedy") for m in learned] + sampled
                         + [(r, "greedy") for r in rules])
        fig_main_bars(S, table_methods)
        suites = [s for s in ["10x10", "15x15", "20x20", "ta 15x15", "ta 20x15", "ta 20x20", "ta 30x15",
                              "ta 30x20", "ta 50x15", "ta 50x20", "ta 100x20", "OR-Lib classic"]
                  if any(k[0] == s for k in S)]
        fig_generalization(S, [OURS, "GNN-BC (imitation only)", "MLP-BC+PPO (no message passing)",
                               "FDD/MWKR", "MWKR"], suites)
        fig_runtime_tradeoff(S, table_methods + [("CP-SAT (8 workers)", "greedy")])
        write_tables(S, table_methods, suites)
        jobheavy = jobheavy_analysis(S, suites)
        if jobheavy:
            fig_jobheavy(jobheavy)
            fig_jobheavy(jobheavy, "jobheavy_slide.png", slide=True)
            write_jobheavy_table(jobheavy)
        export_report_data(S, table_methods, suites, jobheavy)
    if (RES / "robust_noise.csv").exists():
        fig_robustness([OURS, "GNN-BC (imitation only)", "MLP-BC+PPO (no message passing)", "FDD/MWKR",
                        "MWKR", "CP-SAT (on estimates)"])
    if Path("data/test_10x10.npz").exists():
        fig_gantt()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
