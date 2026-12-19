# Defense notes: GraphDispatch (Project 2)

These are notes for the oral discussion, not a deliverable. Every number comes from `results/report_data.json`,
the same source the report and the slides use.

## Numbers to know

| Fact | Value |
|---|---|
| Test set | 100 unseen 10x10 instances, all solved to proven optimality by CP-SAT (1.16 s each) |
| Proposed GNN-BC+PPO, greedy | 12.51 ± 0.53 % gap (5 seeds) |
| Proposed, best of 32 samples | 7.44 ± 0.23 % (the best learned result) |
| Best rule (FDD/MWKR) / SPT / Random | 17.85 % / 50.77 % / 37.45 % |
| Ours vs. best rule (paired, 100 instances) | -5.34 pp, 95% CI [-6.41, -4.28] |
| PPO over imitation (GNN-BC 13.98 %) | -1.47 pp, CI [-2.09, -0.84] |
| Group advantage vs critic+GAE (13.89 %) | -1.38 pp, CI [-1.99, -0.76]; GAE kept its warm start on 2 of 5 seeds |
| Warm start vs from scratch (20.36 %) | -7.85 pp |
| **No message passing (MLP-BC+PPO) 10.96 %** | ours is **worse** by 1.55 pp, CI [1.01, 2.07] |
| GNN vs MLP on larger groups | GNN better on **10 of 11** (e.g. 20x20: 8.49 vs 11.44; ta 30x20: 27.6 vs 34.9) |
| Ours vs best rule on larger groups | better on 8 of 11; worse on ta 50x15, 50x20, 100x20 (+4.1, +4.9, +7.4 pp) |
| **Extension:** job-heavy fine-tune (40 iter. on 20x10…50x10) | ta 50x15 24.81 → 16.71 %, 50x20 28.26 → 18.53 %, 100x20 19.99 → 11.96 %; ahead of the best rule on **11 of 11** larger groups (100x20 within noise) |
| Control: same 40 iterations on 10x10 | job-heavy groups only −2.0 to −4.6 pp; the job-heavy fine-tune beats it by 5.1–6.1 pp on all three |
| Cost of specialising | +0.64 to +1.65 pp on square groups (10x10 +0.88); the control loses nothing significant |
| Job-heavy validation gap | 17.02 % → 9.44 % (control 13.53 %); 37 min per run, no expert data |
| Apple GPU (MPS) vs CPU | 0.86–0.93 vs 1.17–1.22 M nodes/s per PPO update, at every size: the CPU wins |
| Imitation accuracy GNN vs MLP | 49.4 % vs 41.3 % (but the GNN rolls out worse: covariate shift) |
| ±30 % duration error | ours +3.55 pp, FDD/MWKR +2.08 pp, CP-SAT plan +6.71 pp (still best at 6.71 %) |
| Unseen machine downtime | ours 12.12 %, FDD/MWKR 16.90 %, MLP 10.92 % |
| Model | 22,274 parameters, hidden 32, 3 layers |
| Training per run (shared laptop) | BC about 15 min, PPO fine-tune about 25 min, MLP runs about 9 min |
| Greedy inference | 129 ms per 10x10 instance, 2.17 s per 20x20 (batched, loaded machine) |

## The 30-second pitch

The job shop is the problem. The state is a disjunctive graph, and every step picks the job whose next operation is
dispatched. A small relation-typed GNN (22k parameters) scores the candidate jobs. It is trained in two stages, both
on a laptop CPU. First it imitates optimal CP-SAT schedules; then PPO fine-tunes it with a critic-free,
group-relative advantage. We compare it with six dispatching rules, CP-SAT, an RL policy without message passing,
an imitation-only GNN, and three ablations, using 5 seeds and paired bootstrap CIs. We also test larger sizes, the
public benchmarks, noisy durations and unseen machine downtime.

## Likely questions

**Is the method novel?**
No, and the report says so. The MDP follows L2D (Zhang et al. 2020), and the layer is a GIN/R-GCN-style
relation-typed update. What is our own: an O(N) encoder that needs no sparse operations (job messages are tensor
shifts, machine messages are one gather); a training recipe (imitation warm start plus group-relative PPO) that
makes RL practical in minutes; and the evaluation protocol (equal-parameter ablations, paired CIs, robustness).

**How do you guarantee feasibility?**
By construction. The action is a job, not an operation or a start time. The job's next operation is the only
eligible one (precedence), and it is inserted at the earliest gap on its machine where it fits (machine capacity).
Finished jobs are masked out. `schedule.verify` re-checks precedence, overlap and downtime, and the tests run it on
every rule and policy. Feasibility rate is 100% by design, so there are no penalty terms.

**Why this reward? Why gamma = 1?**
r_t = (LB_t - LB_{t+1}) / Z. The sum telescopes to (LB_0 - C_max) / Z, so the return is exactly the negative
normalised makespan plus a constant. Discounting would bias the policy toward cheap early steps for no benefit in a
fixed-length episode (n·m steps). Dividing by Z (the trivial lower bound) makes the reward scale the same for every
instance size.

**Why imitation first? Isn't using CP-SAT cheating?**
CP-SAT is used only at training time, on 400 small instances that it solves to proven optimality in about a
minute. At test time the policy is a constructive heuristic that runs in milliseconds and scales linearly in the
number of steps, while CP-SAT's cost grows exponentially. From-scratch PPO with the same 40-iteration budget is our
"GNN-PPO from scratch" ablation, and it is far worse. L2D trains for about 10,000 iterations; we have 40.

**Why a group-relative advantage instead of a critic?**
Most of the variance in the return comes from how hard the instance is, not from the policy's choices. Sampling 8
schedules of the same instance and subtracting their mean cancels that variance exactly, so no value network is
needed (the POMO / GRPO idea). The critic + GAE variant is the ablation.

**Why does the MLP (no message passing) beat the GNN at 10x10?**
It does with greedy decoding (10.96% vs 12.51%, significant). That is our main negative result, and we report it as
such. But the picture reverses in two places: with best-of-32 sampling (GNN 7.44% vs MLP 8.78%) and on every larger
size except one (GNN better on 10 of 11 groups). So the graph structure pays off out of distribution. Likely
reasons for the in-distribution result:
1. The node features already contain what message passing would aggregate: lower bounds, job work left, machine
   load left and machine ready time.
2. Machine arcs only connect operations that are already scheduled, so the graph never shows which candidates
   compete for the same machine. Edges between unscheduled operations are the first item of future work.
3. The GNN imitates better (49% vs 41% accuracy) but rolls out worse, which is the signature of covariate shift.
   DAgger or self-labelling would address it.

**Why is critic+GAE worse?**
The critic starts untrained after imitation, so its advantage estimates are noisy during a 40-iteration fine-tune.
On 2 of 5 seeds, fine-tuning never beat the warm start on validation, so those seeds kept the imitation policy.
The group baseline needs no extra network and is informative from the first iteration.

**Why do the rules win on Taillard 50x15, 50x20 and 100x20?**
These instances have 2.5-5 times more jobs than machines, far from the 10x10 training distribution. We tested that
explanation directly (report Section 6.7). Continuing PPO for 40 iterations on job-heavy 10-machine instances
(20x10 to 50x10) improves all three groups by 8-10 pp. The policy then beats the best rule on all 11 larger groups:
significantly on 50x15 and 50x20, and within noise on 100x20.

**Isn't that just "more training"?**
No, and we checked. A control spends the same 40 iterations on 10x10, from the same checkpoints and with the same
checkpoint selection. It helps the job-heavy groups by only 2.0-4.6 pp, and the job-heavy fine-tune beats it on all
three by 5.1-6.1 pp (paired CIs exclude zero). So most of the gain comes from the training shapes.

**What does the job-heavy fine-tune cost?**
Specialisation: it is 0.64-1.65 pp worse on the square groups (10x10, 15x15, 20x20, ta 20x20), where the control
loses nothing significant. Training on a mixture of shapes from the start is the next step. It also generalises
across machine counts: training had 10 machines, while the test groups have 15-20 machines and up to 100 jobs.

**Why keep 10 machines in the extension? Why not train on 50x20 directly?**
Cost grows with the square of the instance size, because an episode has N steps and each re-encodes N nodes. A
50x20 iteration costs about 4 times a 50x10 one, roughly 1-1.5 h per seed, so 5 seeds would take several hours on
the laptop. Keeping m = 10 also isolates one variable, the job/machine ratio. Memory is bounded by gradient accumulation over chunks of at most 250k nodes, and a unit test checks that
this gives the same update.

**Why PPO and not DQN?**
The action set is variable-size and masked (only unfinished jobs), and the same network must handle any n. A
masked softmax over candidates handles both, and PPO is the standard choice in this literature. Q-learning over
masked, size-varying action sets is possible but less stable with this budget.

**Train/test leakage?**
None. Training instances are generated on the fly from the run's seed. Validation (seed 1001), test (seed 2010) and
expert (seed 3010) sets are fixed and disjoint. Checkpoint selection uses validation only, and the test set is
evaluated once at the end. The public benchmarks are never used for training or selection.

**Is the setting "dynamic" or "self-adaptive"?**
Only partly, and we are explicit about it. Training is on static instances. Robustness is tested without
retraining: duration estimates with up to +/-30% error, executed with right-shift repair, and machine downtime
windows that were never seen in training. Training under breakdowns and arrivals is future work.

**Why not Go (or C) for the environment?**
We profiled it. The environment costs about 0.3 ms per batched step, while the network forward pass takes 12-27 ms.
Rewriting the environment would speed things up by less than 3% and add a cross-language interface. The network
dominates, and it is already O(N) with hidden size 32.

**Did you use the Apple GPU (Metal / MPS)?**
Yes, we measured it (`scripts/bench_device.py`, results in `results/bench_device.txt`). On the idle M3, a PPO
update ran at 0.86-0.93 million graph nodes per second on MPS against 1.17-1.22 million on 8 CPU threads, at
every size from 10x10 to 50x20. Bigger batches made MPS relatively worse (0.65 million at 1 million nodes per
batch). The reason is the model's shape: with hidden size 32 the matrix products are tiny, and the work is
gathers, padding and LayerNorm, where each GPU kernel launch costs a fixed overhead. Rollouts are worse still,
because the environment is NumPy, so every step would copy the graph to the GPU and the action back. A GPU
pays off for wide layers (hidden 256+) or attention over many nodes, not for this network.

**Why are the timings "pessimistic"?**
The laptop was shared with another long-running job during the experiments. All methods ran under the same
conditions, so the comparisons are fair, but the absolute times are upper bounds.

**What would you do with more time?**
Edges between unscheduled operations that compete for a machine, DAgger or self-labelling, training with
breakdowns, and mixed-shape training from the start, so one policy is good on both square and job-heavy instances.
