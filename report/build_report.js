// Builds report/GraphDispatch_Report.docx from results/report_data.json and figures/*.png.
// Usage: node report/build_report.js
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, AlignmentType, Footer, PageNumber, PageBreak, TableOfContents,
} = require("docx");
const L = require("./lib");
const { P, H1, H2, bullet, numbered, table, figure, code, caption } = L;
const R = require("./results_text");

const data = JSON.parse(fs.readFileSync(process.env.REPORT_DATA || path.join(L.ROOT, "results/report_data.json"), "utf8"));
const META = {
  course: "________________________", student: "Ezzeldin Salah", id: "________________",
  instructor: "________________________", date: "20 December 2026",
};

// ------------------------------------------------------------------ title page
const titlePage = [
  new Paragraph({ spacing: { before: 1800, after: 120 }, children: [new TextRun({ text: "UNDERGRADUATE RESEARCH PROJECT  |  GNN + RL", size: 20, color: "666666", bold: true })] }),
  new Paragraph({ style: "Title", children: [new TextRun("GraphDispatch: Imitation-Warm-Started Graph Reinforcement Learning for Job-Shop Scheduling on a Laptop Budget")] }),
  new Paragraph({ spacing: { after: 600 }, children: [new TextRun({ text: "Experimental results report  -  Project 2: Self-Adaptive Graph RL for Dynamic Job-Shop Scheduling", size: 24, color: "444444" })] }),
  ...[["Course / Department", META.course], ["Student", META.student], ["Student ID", META.id],
    ["Instructor", META.instructor], ["Submission date", META.date],
    ["Source code", "graphdispatch/ (README.md gives exact run commands)"]].map(([k, v]) =>
    new Paragraph({ spacing: { after: 100 }, children: [new TextRun({ text: `${k}:  `, bold: true }), new TextRun(v)] })),
  new Paragraph({ children: [new PageBreak()] }),
];

// ---------------------------------------------------------------------- body
const body = [
  H1("Abstract"),
  P(R.abstract(data)),
  new Paragraph({ children: [new TextRun({ text: "Contents", bold: true, size: 26, color: L.ACCENT })] }),
  new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }),
  new Paragraph({ children: [new PageBreak()] }),

  H1("1. Introduction and problem definition"),
  P("The job-shop scheduling problem (JSSP) asks for a schedule of *n* jobs on *m* machines. Each job is a fixed sequence of operations, each operation needs one specific machine for a given processing time, a machine processes one operation at a time, and the objective is to minimise the makespan *C*max (completion time of the last operation). JSSP is strongly NP-hard {garey1976}, so factories and computing clusters rely on fast **priority dispatching rules** (PDRs) such as Shortest Processing Time (SPT) or Most Work Remaining (MWKR). Rules are fast and transparent but often 15-25% worse than optimal. Exact solvers (CP-SAT, branch-and-bound) are optimal on small instances but their runtime grows quickly with size."),
  P("Learning-based dispatching keeps the cheap, sequential decision process of a PDR and *learns* the priority function. The schedule under construction has a natural graph representation, the disjunctive graph {roy1964,balas1969}, so a graph neural network (GNN) can encode it, and the choice of the next operation is a sequential decision problem that reinforcement learning (RL) can optimise {zhang2020,schulman2017}. This project builds and evaluates such a system under an explicit constraint: **all training must run on a laptop CPU (Apple M3) within minutes per run**."),
  P("**Research questions.**"),
  numbered("**RQ1.** Does the GNN+RL dispatcher beat classical dispatching rules on unseen instances of the training size?"),
  numbered("**RQ2.** Does message passing over the disjunctive graph add value beyond node-local features (GNN vs. an identical network with every edge removed), and which edges matter?"),
  numbered("**RQ3.** What does RL add beyond imitating an exact solver, and which advantage estimator works on a small compute budget?"),
  numbered("**RQ4.** How well does a policy trained only on 10x10 instances generalise to larger and public benchmark instances, and how robust is it to duration uncertainty and machine downtime it never saw in training?"),
  P("**Scope.** Training uses the static JSSP. The *dynamic* aspects named in the project description (changing processing times, machine availability) are evaluated as controlled robustness experiments (Section 6.5) rather than trained for. Fully online rescheduling with arrivals is left for future work (Section 8)."),
  P("**What is (and is not) new.** We do not claim a new architecture: the MDP follows L2D {zhang2020} and the layer is a relation-typed GIN {xu2019,schlichtkrull2018}. The contributions are: (i) an O(N) message-passing implementation that exploits the bounded degree of the disjunctive-graph state (tensor shifts for job arcs, one gather for machine arcs); (ii) a laptop-budget training recipe, behaviour-cloning warm start from CP-SAT optima followed by masked PPO with a critic-free group-relative advantage, with controlled ablations isolating each component; and (iii) a reproducible evaluation protocol with paired statistics, size generalisation and two robustness tests."),

  H1("2. Related work"),
  P("**Dispatching rules and exact methods.** PDRs have been studied for decades; Haupt {haupt1989} and Sels et al. {sels2012} compare dozens of rules and find that composite rules such as FDD/MWKR (flow due date divided by work remaining) are strong for makespan. Giffler and Thompson {giffler1960} characterise active schedules, which left-shift insertion produces. Constraint programming with interval variables (OR-Tools CP-SAT {perron}) is today's practical exact method for small and medium JSSP instances; we use it as the reference solver and as the expert for imitation. Standard benchmarks are Taillard's instances {taillard1993} and the OR-Library classics {beasley1990,fisher1963,lawrence1984,adams1988,applegate1991,storer1992,yamada1992}."),
  P("**Graph neural networks.** Message-passing GNNs such as GCN {kipf2017}, GraphSAGE {hamilton2017}, GAT {velickovic2018} and GIN {xu2019} update node embeddings from neighbour embeddings; R-GCN {schlichtkrull2018} uses separate weights per edge type, which matches the two arc types of a disjunctive graph (job precedence and machine order)."),
  P("**Learning for combinatorial optimisation.** Pointer networks {vinyals2015} and RL-trained attention models {bello2017,kool2019} showed that neural policies can construct solutions to routing problems; Bengio et al. {bengio2021} survey the field and Khalil et al. {khalil2017} use graph embeddings with Q-learning. For the JSSP, Zhang et al. (L2D) {zhang2020} proposed the disjunctive-graph MDP with GIN + PPO that this work builds on; Park et al. {park2021} and Song et al. {song2023} extend GNN+RL to richer representations and the flexible JSSP; Corsini et al. {corsini2024} show that self-labelling (imitating the policy's own best sampled solutions) can outperform PPO. Ingimundardottir and Runarsson {ingimundardottir2018} learn dispatching rules by imitation of optimal schedules. Mao et al. (Decima) {mao2019} apply GNN+RL to cluster scheduling."),
  P("**RL algorithms and baselines.** PPO {schulman2017} with GAE {schulman2016} is the default policy-gradient method; invalid-action masking is analysed by Huang and Ontanon {huang2022}. For combinatorial problems, POMO {kwon2020} replaces the learned critic with a shared baseline over several rollouts of the same instance, and GRPO {shao2024} uses the same group-relative idea inside a PPO objective. Pre-training a policy by supervised imitation and then improving it with RL is the recipe behind AlphaGo {silver2016}; DAgger {ross2011} addresses the covariate shift of pure imitation."),

  H1("3. Dataset and graph construction"),
  H2("3.1 Instances and splits"),
  P("**Synthetic instances** follow Taillard's distribution {taillard1993}: integer processing times drawn from U[1, 99] and a uniformly random machine order per job. Instances are generated by `graphdispatch.instance.generate` with fixed seeds, so no external data is needed for training. **Public benchmarks** (162 instances) are downloaded from the JSPLIB mirror {jsplib} together with their optimal or best-known makespans: Taillard ta01-ta80 (15x15 up to 100x20) and the OR-Library classics ft, la, abz, orb, swv and yn. They are used **only for testing**. JSPLIB has no explicit licence; the instances themselves are freely distributed for research through OR-Library {beasley1990}, so the files are downloaded by script rather than vendored in the repository."),
  table([
    ["Split", "Size", "Count", "Generator seed", "Reference makespan"],
    ["Training stream", "10x10", "4 new instances / PPO iteration", "[run seed, 0x5EED]", "none (RL) "],
    ["Expert (imitation)", "10x10", "400 (40,000 states)", "3010", "CP-SAT, 400/400 proven optimal"],
    ["Validation (model selection)", "10x10", "100", "1001", "CP-SAT, 100/100 proven optimal"],
    ["Test", "10x10", "100", "2010", "CP-SAT, 100/100 proven optimal"],
    ["Test (generalisation)", "15x15 / 20x20", "50 / 50", "2015 / 2020", R.refNote(data)],
    ["Public benchmarks", "15x15 ... 100x20", "80 Taillard + 81 classic", "-", "optimum, best-known upper bound, or trivial LB (ta71-80)"],
    ...R.jhDataRows(data),
  ], [2.2, 1.3, 2.0, 1.4, 2.6]),
  caption("Table 1. Data splits. Generator seeds are disjoint, and checkpoints are selected on validation only, so no test instance influences training or model selection."),
  H2("3.2 Graph definition"),
  P("The state is the **disjunctive graph** of the partial schedule (Figure 1). **Nodes** are the *n*x*m* operations, laid out job-major (node id *j*m + i*). **Job arcs** O(j,i) -> O(j,i+1) encode precedence and are fixed. **Machine arcs** link operations already scheduled on the same machine in start-time order; they are created as the episode proceeds, and the arcs between unscheduled operations are omitted, as in L2D {zhang2020}. The graph is therefore **directed, heterogeneous in edge type (2 relations x 2 directions), and dynamic within an episode**, with static node identities. Each node has seven features, all normalised by instance-level constants so that the same network can be applied to any instance size (Table 2)."),
  ...figure("figures/disjunctive_graph.png", 470, "Figure 1. Disjunctive-graph state of a 3x3 instance after four dispatches. Filled nodes are scheduled (colour = machine); dashed arcs are machine-order arcs added by scheduling; thick rings are the candidates, one per unfinished job."),
  table([
    ["Feature", "Definition (Z = max(longest job, most loaded machine))"],
    ["scheduled", "1 if the operation has been placed"],
    ["lb_completion", "lower bound on completion time / Z (exact once scheduled)"],
    ["duration", "processing time / largest processing time in the instance"],
    ["job_work_left", "remaining work of the job from this operation on / Z (0 once scheduled)"],
    ["machine_load_left", "unscheduled work on this operation's machine / Z"],
    ["candidate", "1 if it is the next operation of its job"],
    ["machine_ready", "end of the current timeline of its machine / Z"],
  ], [2.0, 7.0]),
  caption("Table 2. Node features. No edge or global features are used; the global context comes from mean pooling."),
  P("**Limitations of the data.** The synthetic distribution is the same one used to build the Taillard benchmarks, so the public test is a change of *size* rather than of *distribution*. The 15x15 and 20x20 references are CP-SAT solutions under a time limit and are upper bounds, so gaps on those sets are slightly optimistic for every method alike. Conversely, JSPLIB lists no bound for ta71-ta80 (100x20), so their gap is measured against the trivial lower bound and is never understated. One classic instance, orb07, contains a zero-duration operation, which the environment does not model, so it is excluded (81 classic instances remain)."),

  H1("4. Methodology"),
  H2("4.1 Environment (MDP)"),
  table([
    ["Element", "Definition"],
    ["State s_t", "disjunctive graph with node features (Section 3.2)"],
    ["Action a_t", "choose an unfinished job; its next operation is placed at the earliest feasible start on its machine, inserting into an idle gap when it fits (permissible left shift {zhang2020}); already placed operations never move"],
    ["Invalid actions", "finished jobs are masked (logit set to -1e9 before the softmax); every remaining action is feasible by construction, so no penalty is needed"],
    ["Transition", "deterministic: update the machine timeline, re-link machine arcs, update completion lower bounds of the job's remaining operations"],
    ["Reward r_t", "(LB_t - LB_{t+1}) / Z, where LB_t is the largest completion-time lower bound over all operations"],
    ["Return", "telescopes to (LB_0 - C_max) / Z, so maximising return is exactly minimising makespan; scale-free across sizes"],
    ["Discount, horizon", "gamma = 1; every episode has exactly n*m steps"],
    ["Simulator type", "exact synthetic simulator; optional fixed downtime windows on machines (robustness only)"],
  ], [1.8, 7.2]),
  caption("Table 3. The dispatching MDP."),
  P("Environment correctness is covered by a 24-test `pytest` suite. It checks that the gap-insertion routine matches brute force; that every rollout gives a feasible schedule according to an independent checker; that the rewards sum to (LB_0 - C_max)/Z; that machine arcs follow start-time order; that downtime windows are respected; that CP-SAT reproduces the known optimum of ft06 (55); and that replaying an optimal schedule through the environment reproduces it."),
  H2("4.2 Graph encoder and policy"),
  P("Every operation has at most one job predecessor/successor and at most one machine predecessor/successor. A message-passing layer therefore needs no adjacency matrix: **job messages are tensor shifts** along the operation axis of the job-major layout, and **machine messages are a single index gather**. One layer costs O(N) and the parameters do not depend on *n* or *m*. Profiling showed this matters: training time is dominated by the network, not the environment (0.3 ms to build an observation versus about 12 ms per forward pass for 32 graphs), so this is where optimisation pays off. A dense adjacency version would cost O(N^2) per layer. Each of the three layers computes"),
  ...code(["m_i^r = h_{nbr_r(i)}   for r in {job-pred, job-succ, machine-pred, machine-succ}  (zero if absent)",
    "h_i'  = LayerNorm( h_i + MLP_l( [ h_i || m_i^1 || m_i^2 || m_i^3 || m_i^4 ] ) )"]),
  P("This is a GIN-style update {xu2019} with relation-specific input blocks (as in R-GCN {schlichtkrull2018}), plus a residual connection. The **actor** scores each candidate job by MLP([h_candidate || mean_i h_i]) and applies a masked softmax over jobs; the **critic** (used only by the GAE ablation) is MLP(mean_i h_i). With hidden size 32 the model has 22,274 parameters. Disabling a relation feeds zeros in place of its messages, so the *no-message-passing* baseline and the *no-machine-arc* ablation have **exactly the same parameter count** as the full model, and the comparison isolates the graph structure alone."),
  H2("4.3 Training: imitation warm start, then PPO"),
  P("**Stage 1 - behaviour cloning (BC).** CP-SAT solves 400 random 10x10 instances to proven optimality (71 s in total). Replaying each optimal schedule in order of operation start times through the environment gives a sequence of states, each labelled with the job whose next operation starts first. Because every replayed operation can start no later than in the optimal schedule, the replay reproduces the optimum (verified for all 400). The policy is trained with cross-entropy for 8 epochs (Adam, lr 1e-3, batch 256)."),
  P("**Stage 2 - masked PPO fine-tuning.** Each iteration draws 4 new random instances and samples 8 schedules for each. Every step of trajectory *k* gets the advantage A_k = (mean of the group's C_max/Z - C_k/Z), normalised over the batch. This is a critic-free, instance-conditioned baseline (POMO {kwon2020}, GRPO {shao2024}): instance difficulty cancels inside a group, so the variance is far lower than a learned critic gives early in training. The clipped PPO objective {schulman2017} is optimised for 2 epochs over 4 minibatches with entropy bonus 0.01, gradient clipping 0.5 and a linearly decayed learning rate (3e-4 to 3e-5), for 40 iterations (1,280 episodes). The checkpoint with the lowest validation makespan, including the warm start itself, is kept."),
  ...code([
    "Algorithm: GNN-BC+PPO",
    "1  E <- {(s, a*)} from CP-SAT optima of 400 instances      # expert replay",
    "2  theta <- argmin CE(pi_theta(.|s), a*) over E, 8 epochs  # behaviour cloning",
    "3  for it = 1..40:",
    "4      draw 4 instances; roll out 8 sampled schedules each with pi_theta (masked)",
    "5      A_k <- mean_group(C/Z) - C_k/Z  for every step of trajectory k",
    "6      2 epochs x 4 minibatches of the PPO clipped loss + 0.01 * entropy",
    "7      every 5 iterations: greedy validation on 100 instances; keep best theta",
  ]),
  caption("Algorithm 1. Training pipeline of the proposed method."),
  P("**Inference.** *Greedy* decoding takes the arg-max action (deterministic, one schedule). *Best-of-32* samples 32 schedules in one batch and keeps the shortest; this trades a little runtime for quality and is reported separately."),

  H1("5. Experimental setup"),
  H2("5.1 Compared methods"),
  table([
    ["Method", "Type", "Purpose"],
    ["SPT, MWKR, MOR, FIFO, FDD/MWKR, Random", "heuristic", "classical baselines (critical ratio needs due dates; FDD/MWKR is its makespan analogue {sels2012})"],
    ["CP-SAT (OR-Tools 9.15, 8 workers)", "exact", "reference optimum / upper bound; runtime comparison"],
    ["GNN-BC (imitation only)", "GNN, no RL", "GNN-based non-RL baseline"],
    ["MLP-BC+PPO / MLP-BC", "RL, no GNN", "RL baseline without a learned graph encoder (all edges removed)"],
    ["GNN-BC+PPO w/o machine arcs", "ablation", "is the disjunctive information useful?"],
    ["GNN-BC+PPO w/ critic+GAE", "ablation", "group-relative vs. learned-critic advantage"],
    ["GNN-PPO from scratch", "ablation", "is the imitation warm start needed on this budget?"],
    ["GNN-BC+PPO (ours)", "GNN + RL", "proposed method"],
  ], [3.2, 1.5, 4.3]),
  caption("Table 4. Methods. All rules and policies use the same environment and schedule builder, so they differ only in which job they choose."),
  H2("5.2 Hyperparameters, budget and hardware"),
  P("All learned variants share the encoder (3 layers, hidden size 32) and the PPO settings of Section 4.3. Every PPO variant gets the same budget of 40 iterations x 32 episodes. The from-scratch variant uses a larger learning rate (1e-3), chosen in pilot runs because 3e-4 barely moved a randomly initialised policy. BC variants train for 8 epochs on the same 40,000 expert states. Hyperparameters were set in short pilot runs on the validation set only (Appendix A) and are stored in `configs/*.yaml`."),
  P(R.hardware(data)),
  H2("5.3 Evaluation protocol"),
  bullet("**Metric.** Optimality gap = 100 x (C_max - C_ref) / C_ref, where C_ref is the CP-SAT optimum (all 10x10 sets) or the best-known bound (benchmarks)."),
  bullet("**Seeds and statistics.** 5 independent seeds per learned variant. Tables report the mean over seeds of the per-seed mean gap, +- the standard deviation across seeds. Paired comparisons on the 10x10 test set use seed-averaged per-instance gaps with a 95% bootstrap confidence interval (10,000 resamples)."),
  bullet("**Generalisation.** Policies trained only on 10x10 are evaluated on 15x15 and 20x20 random instances, on every Taillard size group (15x15 up to 100x20) and on the OR-Library classics."),
  bullet("**Robustness.** (a) Duration uncertainty: every method plans with estimates p_hat = round(p(1+U(-d,d))), d in {0, 0.1, 0.2, 0.3}, and the plan's machine sequences are executed with the true durations (right-shift repair). (b) Machine downtime: each machine is unavailable for one random window with probability 0.5 (start U(0, 0.6Z), length U(0.05, 0.15)Z), known at planning time and never seen in training; the reference is CP-SAT on the same instance with the windows as fixed intervals."),
  bullet("**Runtime.** Batched wall-clock per instance for the whole test set, and training wall-clock per run."),

  ...R.resultsSections(data),

  H1("7. Discussion and limitations"),
  ...R.discussion(data),

  H1("8. Conclusion and future work"),
  ...R.conclusion(data),

  H1("References"),
  ...R.references().map((r) => new Paragraph({ children: L.runs(r, { size: 19 }), spacing: { after: 60 },
    indent: { left: 400, hanging: 400 } })),

  H1("Appendix A. Reproducibility"),
  P("Exact commands (also in README.md). Every run writes `summary.json` with config, seed, best validation score, wall-clock and software versions; `train_log.csv` has per-iteration losses, entropy, KL, clip fraction and validation gap."),
  ...code([
    "python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt",
    "python -m pytest -q                       # 29 tests",
    "bash scripts/run_all.sh                   # data -> 40 training runs -> evaluation -> robustness -> figures",
    "python scripts/train.py --config configs/gnn_bc_ppo.yaml --seed 0   # a single run",
    "node report/build_report.js && node report/build_slides.js           # documents",
  ]),
  P("**Pilot runs used to set hyperparameters (validation set only).** (1) Critic + GAE PPO from scratch (lr 3e-4 and 1e-3) still had a validation gap above 60% after 10 iterations on 10x10, while the group-relative baseline had reached about 20% (already better than MWKR). (2) A from-scratch group-baseline run plateaued around 20% within the budget. (3) Warm-started from a 3-epoch BC policy, PPO with lr 3e-4 improved validation faster than with lr 1e-4. (4) Apple-GPU (MPS) execution was slower than one CPU thread for these graph sizes, so all runs use the CPU."),
  ...R.appendixTables(data),
  P("**Statement on reused code and AI assistance.** No third-party model code or pretrained weights were used. Libraries: PyTorch, NumPy, OR-Tools, Matplotlib, PyYAML, pytest, docx and pptxgenjs. The slide-theme helper `report/vendor/apply_theme.js` is reused from Anthropic's pptx skill. Claude (Anthropic) was used as a coding and writing assistant for implementation, refactoring, tests and drafting this report; all experiments were run locally and every number in this report comes from the logged result files in `results/` and `checkpoints/`."),
];

const doc = new Document({
  creator: META.student, title: "GraphDispatch - Experimental Results Report",
  features: { updateFields: true },
  styles: L.styles, numbering: L.numbering,
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1300, bottom: 1300, left: L.MARGIN, right: L.MARGIN } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [
      new TextRun({ text: "GraphDispatch  |  page ", size: 16, color: "888888" }),
      new TextRun({ children: [PageNumber.CURRENT], size: 16, color: "888888" })] })] }) },
    children: [...titlePage, ...body],
  }],
});

Packer.toBuffer(doc).then((buf) => {
  const out = process.env.REPORT_OUT || path.join(L.ROOT, "report/GraphDispatch_Report.docx");
  fs.writeFileSync(out, buf);
  console.log("wrote", out);
});
