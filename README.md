# GraphDispatch: Graph RL for Job-Shop Scheduling on a Laptop Budget

**Course project (Project 2: Graph RL for Job-Shop Scheduling)** · Ezzeldin Salah (ID: `________`)

A dispatching policy for the job-shop scheduling problem (JSSP). A relation-typed graph neural network
(GNN) reads the **disjunctive graph** of a partial schedule and picks the next operation. The policy is
**warm-started by imitating optimal CP-SAT schedules** and then **fine-tuned with masked PPO** using a
critic-free, group-relative advantage. The full pipeline (data, 40 training runs, evaluation, robustness,
figures) runs on an 8-core Apple M3 without a GPU.

### Headline results

Optimality gap in % (mean ± std over 5 seeds, greedy decoding unless noted). All models were trained on 10x10 only.

| Method | 10x10 test | 20x20 | Taillard 30x20 | OR-Lib classic |
|---|---|---|---|---|
| **GNN-BC+PPO (proposed)** | 12.51 ± 0.53 | **8.49 ± 1.47** | **27.57 ± 3.05** | **17.96 ± 0.92** |
| GNN-BC+PPO, best of 32 samples | **7.44 ± 0.23** | - | - | - |
| MLP-BC+PPO (no message passing) | **10.96 ± 0.51** | 11.44 ± 1.57 | 34.86 ± 2.57 | 20.06 ± 1.57 |
| GNN-BC (imitation only) | 13.98 ± 0.51 | 9.51 ± 1.62 | 27.55 ± 2.77 | 19.33 ± 1.19 |
| GNN-PPO from scratch | 20.36 ± 2.68 | 15.92 ± 2.33 | 34.54 ± 2.53 | 25.59 ± 1.89 |
| FDD/MWKR (best rule on 10x10) | 17.85 | 12.85 | 31.01 | 23.42 |

* Against the best rule on 10x10 the proposed method is better by 5.34 pp (paired 95% CI [-6.41, -4.28]). PPO
  improves on imitation by 1.47 pp, and the group-relative advantage beats critic+GAE by 1.38 pp.
* **Honest negative result:** at the training size, the identical network *without* message passing is
  significantly better with greedy decoding (+1.55 pp, CI [1.01, 2.07]). The GNN imitates the expert more
  accurately (49% vs 41%) but rolls out worse, which points to covariate shift.
* **But the graph pays off at scale:** the GNN beats the no-message-passing network on 10 of 11 larger test groups,
  and it beats the best rule on 8 of 11. The rules still win on the job-heavy Taillard 50x15, 50x20 and 100x20.
* **Extension, job-heavy fine-tuning:** 40 more PPO iterations on job-heavy instances (20x10 … 50x10) fix those
  three groups and put the policy ahead of the best rule on all 11 larger groups (on ta 100x20 within noise). A
  control with the same extra training on 10x10 shows that most of the gain comes from the training shapes. The
  price is 0.6–1.7 pp on square instances ([details below](#extension-job-heavy-fine-tuning)).

### Extension: job-heavy fine-tuning

The 10x10 policy lost to the rules only where jobs outnumber machines 2.5 to 5 times. Starting from each seed's
proposed checkpoint, PPO continued with the unchanged recipe for 40 iterations on random 20x10, 30x10, 40x10 and
50x10 instances in rotation. The machine count stays at 10, so the job/machine ratio is the only variable.
Checkpoints are selected on 64 job-heavy validation instances. The **control** spends the same 40 iterations on
10x10, with the same selection. No expert data is needed. Each run took about 37 min, with 5 seeds and the control
in parallel on the M3.

| Group (jobs/machine) | Ours (10x10) | + job-heavy fine-tune | Control: +40 iter. 10x10 | Best rule |
|---|---|---|---|---|
| 10x10 (1.0) | 12.51 ± 0.53 | 13.38 ± 0.75 | **12.29 ± 0.57** | 17.85 (FDD/MWKR) |
| 20x20 (1.0) | **8.49 ± 1.47** | 9.13 ± 1.64 | 8.62 ± 0.75 | 12.85 (FDD/MWKR) |
| ta 30x15 (2.0) | 27.50 ± 1.97 | **22.60 ± 0.81** | 26.29 ± 3.68 | 28.30 (FDD/MWKR) |
| ta 50x15 (3.3) | 24.81 ± 0.88 | **16.71 ± 2.27** | 21.93 ± 2.31 | 20.68 (FIFO) |
| ta 50x20 (2.5) | 28.26 ± 1.11 | **18.53 ± 1.96** | 23.62 ± 3.01 | 23.34 (FDD/MWKR) |
| ta 100x20 (5.0) | 19.99 ± 1.52 | **11.96 ± 3.56** | 18.01 ± 1.98 | 12.62 (MOR) |

* On the three job-heavy groups the fine-tune improves by 8.0–9.7 pp, and the paired CIs exclude zero. It beats the
  best rule there significantly on 50x15 and 50x20; on 100x20 the 0.66 pp lead is within noise.
* The control also helps on those groups (2.0–4.6 pp), but the job-heavy fine-tune beats it on all three by
  5.1–6.1 pp. So most of the gain comes from the training shapes, not from training longer.
* Specialisation cost: 0.64–1.65 pp worse on 10x10, 15x15, 20x20 and ta 20x20, where the control loses nothing
  significant. Mixed-shape training from the start is the obvious next step.
* Reproduce: `bash scripts/run_jobheavy.sh` (needs the main study's `gnn_bc_ppo` checkpoints and
  `python scripts/make_datasets.py --only val_20x10 val_30x10 val_40x10 val_50x10`). The full table, with paired
  CIs, is at the end of [`results/tables.md`](results/tables.md); see also report Section 6.7.

Full tables: [`results/tables.md`](results/tables.md); figures: [`figures/`](figures). Both are produced by
`scripts/make_figures.py`. The report (`report/GraphDispatch_Report.docx`) and slides
(`report/GraphDispatch_Slides.pptx`) are built from the same files.

---

## 1. Quick start

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                        # 29 tests: env correctness, baselines, model, PPO
bash scripts/run_all.sh                    # reproduce everything (about 4 h on an idle 8-core M3; JOBS=6)
```

**Principal experiment only (about 25 min):** the proposed method, seed 0, on the 10x10 test set against the rules.

```bash
python scripts/make_datasets.py --only val_10x10 test_10x10 expert_10x10   # CP-SAT optima, ~2 min
python scripts/train.py --config configs/gnn_bc.yaml --seed 0              # imitation warm start
python scripts/train.py --config configs/gnn_bc_ppo.yaml --seed 0          # PPO fine-tuning
python scripts/evaluate.py --shard quick --rules --configs configs/gnn_bc_ppo.yaml --seeds 0 --suites 10x10
python scripts/summarize.py && cat results/summary.csv
```

Step by step (what `run_all.sh` does):

| Step | Command | Output |
|---|---|---|
| Benchmarks | `python scripts/download_benchmarks.py` | `data/benchmarks/` (162 public instances + bounds; 161 used, see below) |
| Datasets | `python scripts/make_datasets.py` | `data/{val,test}_*.npz` with CP-SAT references, `data/expert_10x10.npz` |
| Train one run | `python scripts/train.py --config configs/gnn_bc_ppo.yaml --seed 0` | `checkpoints/gnn_bc_ppo/seed0/` |
| Train all | `python scripts/run_experiments.py --configs configs/*.yaml --seeds 0 1 2 3 4` | resumable, parallel |
| Evaluate | `python scripts/evaluate.py --shard rules --rules --cpsat`, then one shard per config, e.g. `python scripts/evaluate.py --shard gnn_bc_ppo --configs configs/gnn_bc_ppo.yaml --sample-suites 10x10` | `results/eval/<shard>.csv` |
| Merge | `python scripts/summarize.py` | `results/eval_long.csv`, `results/summary.csv` |
| Robustness | `python scripts/robustness.py --configs configs/gnn_bc_ppo.yaml configs/gnn_bc.yaml configs/mlp_bc_ppo.yaml` | `results/robust_*.csv` |
| Figures/tables | `python scripts/make_figures.py` | `figures/*.png`, `results/tables.md` |

PPO configs warm-start from the seed-matched BC checkpoint (`init_checkpoint`), so phase A (`*_bc`)
must finish before phase B (`*_bc_ppo*`). `run_all.sh` handles the order.

## 2. Problem and MDP

| Element | Definition |
|---|---|
| Graph | Disjunctive graph. **Nodes** = the n·m operations. **Job arcs** (fixed) link consecutive operations of a job. **Machine arcs** link operations already scheduled on the same machine, in start-time order, and are added as the episode proceeds. Directed, typed edges; the graph is dynamic within an episode. |
| Node features (7) | scheduled flag · completion-time lower bound / Z · duration / max duration · job work remaining / Z · machine unscheduled load / Z · candidate flag · machine ready time / Z. Here Z is the trivial makespan lower bound, which makes every feature independent of instance scale. |
| Action | Choose a job. Its next operation is placed at the earliest feasible start on its machine (left-shift insertion into idle gaps). Finished jobs are **masked**, so every action is feasible. |
| Reward | r_t = (LB_t − LB_{t+1}) / Z, where LB is the largest completion-time lower bound. The return telescopes to (LB_0 − C_max)/Z, so maximising return minimises makespan. γ = 1. |
| Episode | Exactly n·m steps; ends when every operation is scheduled. |
| Environment | Synthetic, exact simulator (static JSSP). Downtime windows and duration noise are used only for robustness tests. |

## 3. Method

* **Encoder** ([graphdispatch/model.py](graphdispatch/model.py)): 3 relation-typed GIN-style layers
  (hidden size 32, residual connections and LayerNorm). Each operation has at most one job
  predecessor/successor and at most one machine predecessor/successor, so a layer costs **O(N)**: job
  messages are tensor shifts (the job-major layout makes job arcs implicit) and machine messages are one
  index gather. The same weights run on any instance size.
* **Policy/critic**: candidate score = MLP([h_op ‖ mean-pool(h)]), masked softmax over jobs.
* **Imitation warm start** ([graphdispatch/imitation.py](graphdispatch/imitation.py)): 400 random
  10x10 instances solved to proven optimality by CP-SAT. Replaying their operations in start-time order
  gives 40k labelled states (the replay provably reproduces the optimum; see tests).
* **PPO fine-tuning** ([graphdispatch/ppo.py](graphdispatch/ppo.py)): clipped surrogate, 8 sampled
  schedules per instance, advantage A_k = (mean group makespan − C_k)/Z. This baseline is critic-free
  (as in POMO / GRPO). The `gae` option gives standard critic + GAE(λ) PPO for the ablation.

## 4. Experiments

| Config | Role |
|---|---|
| `gnn_bc_ppo` | **Proposed**: GNN, BC warm start, PPO (group advantage) |
| `gnn_bc` | GNN-based **non-RL** baseline (imitation only) |
| `mlp_bc_ppo` / `mlp_bc` | RL baseline **without a GNN**: same network and parameter count, all edges removed |
| `gnn_bc_ppo_jobonly` / `gnn_bc_jobonly` | Ablation: no machine (disjunctive) arcs |
| `gnn_bc_ppo_gae` | Ablation: learned critic + GAE instead of the group baseline |
| `gnn_ppo` | Ablation: no imitation warm start (PPO from scratch, same PPO budget) |
| `gnn_bc_ppo_jobheavy` | Extension: the proposed policy fine-tuned on job-heavy shapes (20x10 … 50x10) |
| `gnn_bc_ppo_more10x10` | Control for the extension: the same extra PPO budget on 10x10 |
| rules | SPT, MWKR, MOR, FIFO, FDD/MWKR, Random, run in the **same** environment |
| CP-SAT | Exact reference (OR-Tools); proven optimal on all 10x10 sets |

Protocol: 5 seeds per learned variant (mean ± std over seeds). Instance seeds are disjoint for
train (stream seeded `[seed, 0x5EED]`), validation (1001), test (2010/2015/2020) and expert (3010) data.
The checkpoint is selected on validation only. Generalisation: trained on 10x10 only, tested on 15x15,
20x20, Taillard ta01–ta80 (15x15 … 100x20) and the OR-Library classics. Robustness: planning with
±10/20/30% duration-estimate error, and machine downtime that never appears in training.

## 5. Data provenance and licences

* **Synthetic instances**: generated by `graphdispatch.instance.generate` (Taillard 1993 distribution: U[1,99]
  processing times, random machine routes). No external data.
* **Public benchmarks**: downloaded from the JSPLIB mirror (<https://github.com/tamy0612/JSPLIB>,
  `instances.json` provides optima/best-known upper bounds). The instances originate from Taillard (1993),
  Fisher & Thompson (1963), Lawrence (1984), Adams et al. (1988), Applegate & Cook (1991),
  Storer et al. (1992) and Yamada & Nakano (1992), and are distributed through OR-Library
  (Beasley 1990) for research use. JSPLIB states no explicit licence, so the files are **not vendored**;
  the script downloads them.
* Two data issues are handled explicitly in `graphdispatch/benchmarks.py`: `orb07` contains a zero-duration
  operation and is excluded (the environment assumes positive times), and `ta71`-`ta80` (100x20) have no bound
  in JSPLIB, so their gap is measured against the trivial lower bound. That gap is never understated.

## 6. Reproducibility

* Every run writes `summary.json` with its config, seed, best validation score, wall-clock and software
  versions. Training logs are in `checkpoints/*/seed*/train_log.csv`; checkpoints are `best.pt` / `last.pt`.
* Environment used: macOS (Apple M3, 8 cores, 24 GB), Python 3.12, PyTorch 2.16 (CPU), OR-Tools 9.15.
  Training uses one CPU thread per run (`--threads 1`). The Apple GPU (MPS) was benchmarked with
  `scripts/bench_device.py` (results in `results/bench_device.txt`). It is slower than the CPU at every size
  from 10x10 to 50x20: 0.86–0.93 vs 1.17–1.22 M nodes/s in a PPO update. The 32-wide network is dominated by
  gathers and LayerNorm, not by matrix products.
* Runtimes in the report are wall-clock **on a machine shared with other workloads**. Relative
  comparisons are fair because all methods ran under the same conditions, but absolute times are pessimistic.

## 7. Code structure

```
graphdispatch/   instance.py  env.py  rules.py  cpsat.py  schedule.py  model.py
                 ppo.py  imitation.py  evaluation.py  benchmarks.py  config.py
scripts/         download_benchmarks.py  make_datasets.py  train.py  run_experiments.py
                 evaluate.py  summarize.py  robustness.py  make_figures.py
                 run_all.sh (full pipeline)  run_jobheavy.sh (extension + control)
                 finish_pipeline.sh (merge + figures + documents after training)  bench_device.py (CPU vs MPS)
configs/         one YAML per method variant
tests/           pytest suite
report/          report/slides builders (Node: docx, pptxgenjs) and outputs
```

## 8. Attribution

* Libraries: PyTorch, NumPy, OR-Tools (CP-SAT), Matplotlib, PyYAML, pytest; `docx`/`pptxgenjs` for documents.
* `report/vendor/apply_theme.js` (writes the slide theme into the .pptx) is reused from Anthropic's pptx skill.
* No third-party model code or pretrained weights were used. The environment, GNN, PPO and imitation code
  were written for this project, following the cited papers (L2D for the MDP formulation, GIN/R-GCN for the
  layer, PPO/GAE, POMO/GRPO for the group baseline).
* **AI assistance**: Claude (Anthropic) was used as a coding and writing assistant for implementation,
  refactoring, tests and drafting the documentation. All experiments were executed locally and every
  reported number comes from the logged result files.
