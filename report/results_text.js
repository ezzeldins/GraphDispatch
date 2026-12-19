// Data-driven results, discussion and appendix sections. Every number comes from results/report_data.json.
const L = require("./lib");
const { P, H1, H2, bullet, table, figure, caption } = L;
const { bibliography } = require("./refs");

const OURS = "GNN-BC+PPO (ours)";
const BC = "GNN-BC (imitation only)";
const MLP = "MLP-BC+PPO (no message passing)";
const MLPBC = "MLP-BC (imitation only)";
const JOB = "GNN-BC+PPO w/o machine arcs";
const GAE = "GNN-BC+PPO w/ critic+GAE";
const SCRATCH = "GNN-PPO from scratch";
const RULES = ["FDD/MWKR", "MWKR", "MOR", "FIFO", "SPT", "Random"];

const f1 = (x) => (x === undefined || x === null || Number.isNaN(x) ? "-" : x.toFixed(1));
const f2 = (x) => (x === undefined || x === null || Number.isNaN(x) ? "-" : x.toFixed(2));

function row(data, method, mode = "greedy") {
  return data.main.find((r) => r.method === method && r.mode === mode);
}
function cell(data, method, suite, mode = "greedy") {
  const r = row(data, method, mode);
  return r && r.cells[suite] ? r.cells[suite] : null; // [mean, std, n]
}
function txt(data, method, suite = "10x10", mode = "greedy") {
  const c = cell(data, method, suite, mode);
  if (!c) return "-";
  return c[2] > 1 ? `${f2(c[0])} +- ${f2(c[1])}` : f2(c[0]);
}
const mean = (data, m, s = "10x10", mode = "greedy") => (cell(data, m, s, mode) || [NaN])[0];
function bestRule(data, suite = "10x10") {
  return RULES.filter((r) => cell(data, r, suite)).sort((a, b) => mean(data, a, suite) - mean(data, b, suite))[0];
}
// Paired difference ours - other on 10x10: [mean, lo, hi]; negative = ours better.
function paired(data, other) {
  return data.paired_10x10 && data.paired_10x10[other];
}
const better = (data, o) => { const d = paired(data, o); return !!d && d[2] < 0; }; // ours significantly better
const worse = (data, o) => { const d = paired(data, o); return !!d && d[1] > 0; };  // ours significantly worse
const msAt = (data, m, s, mode = "greedy") => { const r = row(data, m, mode); return r && r.ms ? r.ms[s] : NaN; };
const train = (data, name) => (data.training || []).find((x) => x.name === name);
function noiseInc(data, m) {
  const n = data.noise || {};
  const ds = Object.keys(n[OURS] || {}).sort();
  return n[m] && ds.length ? n[m][ds[ds.length - 1]][0] - n[m][ds[0]][0] : NaN;
}
function verdict(data, other) {
  const d = paired(data, other);
  if (!d) return "not available";
  const [m, lo, hi] = d;
  const ci = `${f2(m)} pp, 95% CI [${f2(lo)}, ${f2(hi)}]`;
  if (hi < 0) return `significantly better (${ci})`;
  if (lo > 0) return `significantly worse (${ci})`;
  return `statistically indistinguishable (${ci})`;
}

// Verdict with an explicit subject, so it cannot be read as describing the other method.
const vs = (data, other) => `the proposed method is ${verdict(data, other)}`;
const fmtMs = (x) => (!Number.isFinite(x) ? "-" : x >= 1000 ? `${(x / 1000).toFixed(2)} s` : `${x.toFixed(1)} ms`);
function genVsMlp(data) {
  const suites = data.suites.filter((s) => s !== "10x10" && cell(data, OURS, s) && cell(data, MLP, s));
  const wins = suites.filter((s) => mean(data, OURS, s) < mean(data, MLP, s));
  return { wins: wins.length, n: suites.length, majority: wins.length > suites.length / 2 };
}

function refNote(data) {
  return "CP-SAT, 20 s / instance (upper bound; see Section 3.2)";
}

function hardware(data) {
  const tr = data.training || [];
  const t = (n) => tr.find((x) => x.name === n);
  const fmt = (n) => (t(n) ? `${f1(t(n).minutes_mean)} +- ${f1(t(n).minutes_std)} min` : "-");
  return `**Hardware and software.** Apple MacBook (M3, 8 CPU cores: 4 performance + 4 efficiency, 24 GB RAM), macOS, Python 3.12, PyTorch 2.16 (CPU) {paszke2019}, OR-Tools 9.15 {perron}. Each run uses one CPU thread, and up to eleven runs trained concurrently. The machine was **shared with an unrelated long-running workload** during the experiments, so wall-clock times below are pessimistic upper bounds. All methods ran under the same conditions, so relative comparisons are fair. Measured training wall-clock per run: GNN-BC ${fmt("gnn_bc")}, PPO fine-tuning ${fmt("gnn_bc_ppo")} (MLP variants: ${fmt("mlp_bc")} and ${fmt("mlp_bc_ppo")}). Creating the expert data took 71 s of CP-SAT time. The whole study (40 runs, evaluation and robustness) is reproduced by one script (Appendix A).`;
}

function abstract(data) {
  const br = bestRule(data);
  const s32 = mean(data, OURS, "10x10", "sample32");
  return `Job-shop scheduling (JSSP) is NP-hard, and in practice it is solved with fast but myopic priority dispatching rules. We study whether a graph neural network (GNN) policy trained with reinforcement learning (RL) can dispatch better under a strict laptop-CPU budget. The state is the disjunctive graph of the partial schedule. A relation-typed GIN encoder with O(N) message passing (tensor shifts for job arcs, one gather for machine arcs) scores the next operation of each job, and invalid actions are masked. The policy is warm-started by behaviour cloning of 400 CP-SAT-optimal schedules and fine-tuned with masked PPO using a critic-free, group-relative advantage. Over 5 seeds on 100 unseen 10x10 instances, the proposed GNN-BC+PPO reaches a ${f2(mean(data, OURS))}% optimality gap with greedy decoding (${f2(s32)}% with best-of-32 sampling), against ${f2(mean(data, br))}% for the best dispatching rule (${br}). Controlled ablations with an identical parameter budget show that ${R_mp(data)}${R_mpGen(data)}, that PPO fine-tuning ${R_rl(data)}, and that ${better(data, SCRATCH) ? "the warm start matters on this budget" : "the warm start does not significantly change the result"} (PPO from scratch: ${f2(mean(data, SCRATCH))}%). Trained only on 10x10, the policy ${R_gen(data)}. ${R_robustShort(data)}${R_jobheavyAbstract(data)} Every training run takes ${trainRange(data)} on one laptop CPU thread, and the full study is reproducible from one script.`;
}

// Short data-driven phrases.
function R_mp(data) {
  const d = paired(data, MLP);
  if (!d) return "message passing effects could not be measured";
  if (d[2] < 0) return `message passing over the disjunctive graph helps (vs. no message passing: ${f2(d[0])} pp)`;
  if (d[1] > 0) return `on the training size the identical network without message passing is significantly better (by ${f2(d[0])} pp)`;
  return `message passing gives no significant gain over the same network without edges (${f2(d[0])} pp, CI includes 0)`;
}
function R_mpGen(data) {
  const g = genVsMlp(data);
  if (!worse(data, MLP) || !g.majority) return "";
  return `, while the GNN generalises better (it beats that network on ${g.wins} of ${g.n} larger test groups)`;
}
function R_rl(data) {
  const d = paired(data, BC);
  if (!d) return "-";
  if (d[2] < 0) return `significantly improves on pure imitation (${f2(d[0])} pp)`;
  if (d[1] > 0) return `does not improve on pure imitation (${f2(d[0])} pp)`;
  return `changes the imitation policy only marginally (${f2(d[0])} pp, not significant)`;
}
function trainRange(data) {
  const t = (data.training || []).map((x) => x.minutes_mean);
  return t.length ? `${Math.floor(Math.min(...t))}-${Math.ceil(Math.max(...t))} minutes` : "minutes";
}
function R_robustShort(data) {
  if (!data.noise) return "";
  const dt = data.downtime || {};
  return `Under +-30% duration-estimate error its realised gap grows by ${f2(noiseInc(data, OURS))} pp (FDD/MWKR: ${f2(noiseInc(data, "FDD/MWKR"))} pp), and under unseen machine downtime it reaches ${f2((dt[OURS] || [NaN])[0])}% against ${f2((dt["FDD/MWKR"] || [NaN])[0])}% for FDD/MWKR.`;
}
function R_gen(data) {
  const suites = data.suites.filter((s) => s !== "10x10");
  const br = (s) => bestRule(data, s);
  const wins = suites.filter((s) => cell(data, OURS, s) && mean(data, OURS, s) < mean(data, br(s), s));
  return `beats the best rule on ${wins.length} of ${suites.length} larger test groups (up to 100x20)`;
}

// ------------------------------------------------------------------ results
function resultsSections(data) {
  const br = bestRule(data);
  const out = [H1("6. Results and analysis")];

  // 6.1 main
  out.push(H2("6.1 Main comparison on unseen 10x10 instances (RQ1)"));
  const methods = [[OURS, "greedy"], [OURS, "sample32"], [BC, "greedy"], [BC, "sample32"], [MLP, "greedy"], [MLP, "sample32"],
    [MLPBC, "greedy"], [JOB, "greedy"], ["GNN-BC w/o machine arcs", "greedy"], [GAE, "greedy"], [SCRATCH, "greedy"],
    ...RULES.map((r) => [r, "greedy"])];
  const rows = [["Method", "Decoding", "Gap 10x10 (%)", "Gap 15x15 (%)", "Gap 20x20 (%)", "ms / instance"]];
  const hl = [];
  for (const [m, mode] of methods) {
    const r = row(data, m, mode);
    if (!r) continue;
    if (m === OURS) hl.push(rows.length);
    rows.push([m, mode === "greedy" ? "greedy" : "best of 32", txt(data, m, "10x10", mode), txt(data, m, "15x15", mode),
      txt(data, m, "20x20", mode), f2(r.ms_10x10)]);
  }
  if (data.cpsat_ms_10x10) rows.push(["CP-SAT (exact, 8 workers)", "-", "0.00 (optimal)", "reference", "reference", f2(data.cpsat_ms_10x10)]);
  out.push(table(rows, [3.3, 1.1, 1.5, 1.5, 1.5, 1.1], { highlightRows: hl, fontSize: 17 }));
  out.push(caption("Table 5. Optimality gap (mean +- std over 5 seeds of the per-seed mean). The 10x10 set is the training size; 15x15 and 20x20 test size generalisation. Best-of-32 sampling was evaluated on 10x10 only. Runtime is batched wall-clock per 10x10 instance on the shared machine."));
  out.push(P(`On the 10x10 test set the proposed **GNN-BC+PPO** reaches **${f2(mean(data, OURS))}%** with greedy decoding, compared with **${f2(mean(data, br))}%** for the best dispatching rule (${br}). In the paired comparison over the 100 test instances, ${vs(data, br)}. Sampling 32 schedules and keeping the best lowers the gap to **${f2(mean(data, OURS, "10x10", "sample32"))}%** at a cost of ${fmtMs(msAt(data, OURS, "10x10", "sample32"))} per instance; on this small size CP-SAT proves optimality in ${fmtMs(data.cpsat_ms_10x10)}, so sampling only pays off where exact search stops scaling (Section 6.6). Classical rules span from ${f2(mean(data, "FDD/MWKR"))}% (FDD/MWKR) to ${f2(mean(data, "SPT"))}% (SPT); a uniformly random dispatcher gives ${f2(mean(data, "Random"))}%, which shows how much an informed priority matters.`));
  out.push(...figure("figures/main_10x10.png", 560, "Figure 2. Optimality gap on the 10x10 test set (lower is better; error bars = std over seeds). Blue = proposed method."));

  // 6.2 graph structure
  out.push(H2("6.2 Does the graph structure help? (RQ2)"));
  const prow = [["Comparison (ours minus other)", "Mean diff. (pp)", "95% bootstrap CI", "Verdict"]];
  for (const o of [BC, MLP, JOB, GAE, SCRATCH, "FDD/MWKR", "MWKR"]) {
    const d = paired(data, o);
    if (!d) continue;
    prow.push([`vs. ${o}`, f2(d[0]), `[${f2(d[1])}, ${f2(d[2])}]`, d[2] < 0 ? "ours better" : d[1] > 0 ? "ours worse" : "no significant difference"]);
  }
  out.push(table(prow, [3.6, 1.4, 1.8, 2.2], { fontSize: 17 }));
  out.push(caption("Table 6. Paired differences in optimality gap on the 100 test instances (seed-averaged per instance; negative = proposed method better)."));
  out.push(P(`Removing all message passing (MLP-BC+PPO: same features, depth and parameter count) gives ${f2(mean(data, MLP))}%; compared with it, ${vs(data, MLP)}. Removing only the machine (disjunctive) arcs gives ${f2(mean(data, JOB))}%; compared with that, ${vs(data, JOB)}. ${R_sampleOrder(data)}${R_mpDiscussion(data)}`));

  // 6.3 RL contribution, advantage estimator, warm start
  out.push(H2("6.3 What does RL add, and what makes it work on a small budget? (RQ3)"));
  out.push(P(`Pure imitation (GNN-BC) reaches ${f2(mean(data, BC))}%. PPO fine-tuning from that warm start gives ${f2(mean(data, OURS))}%, which is ${verdict(data, BC)}. With the same budget, replacing the group-relative advantage by a learned critic with GAE gives ${f2(mean(data, GAE))}%; compared with it, ${vs(data, GAE)}. ${better(data, GAE) ? "A likely reason: the critic starts untrained after BC, so its advantage estimates are noisy during a 40-iteration fine-tune, whereas the group baseline is informative from the first iteration." : "With a warm start, the two advantage estimators end up close; the group baseline reaches this without training a value network."} PPO **from scratch** with the same number of episodes reaches ${f2(mean(data, SCRATCH))}%; ${vs(data, SCRATCH)}${better(data, SCRATCH) ? ": on a laptop budget the imitation warm start is what makes RL practical" : ""}. ${R_keptInit(data)} The learning curves (Figure 3) show how each variant moves from its starting point.`));
  out.push(...figure("figures/learning_curves.png", 520, "Figure 3. Validation gap during PPO (mean +- std over 5 seeds; iteration 0 = initial policy). Warm-started variants start from their BC checkpoint."));

  // 6.4 generalisation
  out.push(H2("6.4 Generalisation to larger and public instances (RQ4)"));
  const suites = data.suites;
  const gm = [OURS, BC, MLP, "FDD/MWKR", "MWKR", "SPT"];
  const grows = [["Suite", ...gm.map((m) => m.replace(" (ours)", "*").replace(" (imitation only)", "").replace(" (no message passing)", ""))]];
  for (const s of suites) {
    const best = gm.filter((m) => cell(data, m, s)).sort((a, b) => mean(data, a, s) - mean(data, b, s))[0];
    grows.push([s, ...gm.map((m) => (cell(data, m, s) ? (m === best ? `**${f2(mean(data, m, s))}**` : f2(mean(data, m, s))) : "-"))]);
  }
  out.push(table(grows, [1.6, 1.3, 1.3, 1.4, 1.2, 1.1, 1.0], { fontSize: 16 }));
  out.push(caption("Table 7. Mean optimality gap (%) with greedy decoding, models trained on 10x10 only (std over seeds in Appendix Table A1). Bold = best in row. ta = Taillard groups; OR-Lib classic = ft, la, abz, orb, swv, yn (81 instances). ta 100x20 gaps are measured against the trivial lower bound."));
  out.push(P(R_genDiscussion(data)));
  out.push(...figure("figures/generalization.png", 560, "Figure 4. Gap versus instance group (greedy decoding). The policy never saw instances larger than 10x10."));

  // 6.5 robustness
  out.push(H2("6.5 Robustness: uncertain durations and machine downtime"));
  if (data.noise) {
    const nm = [OURS, BC, MLP, "FDD/MWKR", "MWKR", "SPT", "CP-SAT (on estimates)"];
    const deltas = Object.keys(data.noise[OURS] || {}).sort();
    const nrows = [["Method", ...deltas.map((d) => `d = ${Math.round(100 * d)}%`), "Downtime"]];
    for (const m of nm) {
      if (!data.noise[m]) continue;
      const dt = data.downtime && data.downtime[m];
      nrows.push([m, ...deltas.map((d) => f2(data.noise[m][d][0])), dt ? f2(dt[0]) : "-"]);
    }
    out.push(table(nrows, [3.2, 1.1, 1.1, 1.1, 1.1, 1.2], { fontSize: 17, highlightRows: [1] }));
    out.push(caption("Table 8. Realised gap (%) to the true optimum when planning with noisy duration estimates (+-d) and executing with the true durations; last column: gap to CP-SAT under unseen machine downtime."));
    out.push(P(R_robustDiscussion(data)));
    out.push(...figure("figures/robustness.png", 600, "Figure 5. Left: realised gap versus duration-estimate error. Right: gap under machine downtime that was never seen in training."));
  }

  // 6.6 runtime
  out.push(H2("6.6 Computational cost"));
  out.push(P(`Greedy inference takes ${fmtMs(row(data, OURS, "greedy").ms_10x10)} per 10x10 instance (batched, CPU), compared with ${fmtMs(row(data, "FDD/MWKR", "greedy").ms_10x10)} for FDD/MWKR running through the same environment and ${fmtMs(data.cpsat_ms_10x10)} for CP-SAT to prove optimality. The picture changes with size: on the 20x20 set CP-SAT did not prove optimality for any instance within its 20 s limit, while the policy constructs a 20x20 schedule in ${fmtMs(msAt(data, OURS, "20x20"))} (greedy, batched, on the shared machine). Figure 6 places every method on the quality-runtime plane.`));
  out.push(...figure("figures/runtime_tradeoff.png", 470, "Figure 6. Quality versus runtime on the 10x10 test set (log-scale time)."));
  out.push(...figure("figures/gantt.png", 560, "Figure 7. Example 10x10 test schedules: FDD/MWKR, the proposed policy and the CP-SAT optimum (colour = job)."));
  out.push(...R_jobheavySection(data));
  return out;
}

function R_sampleOrder(data) {
  const o = cell(data, OURS, "10x10", "sample32"), m = cell(data, MLP, "10x10", "sample32");
  if (!o || !m) return "";
  const rev = (o[0] < m[0]) !== (mean(data, OURS) < mean(data, MLP));
  return `With best-of-32 sampling the order ${rev ? "reverses" : "is the same"}: ${f2(o[0])} +- ${f2(o[1])}% for the GNN against ${f2(m[0])} +- ${f2(m[1])}% for the MLP${o[1] < m[1] ? ", with a much smaller spread across seeds for the GNN" : ""}. `;
}

function R_keptInit(data) {
  const ppo = (data.training || []).filter((t) => t.algo === "ppo" && t.name !== "gnn_ppo");
  const kept = ppo.filter((t) => t.kept_init > 0);
  const none = ppo.filter((t) => t.kept_init === 0).map((t) => t.label);
  if (!ppo.length) return "";
  const k = kept.map((t) => `${t.label} on ${t.kept_init} of ${t.n_seeds} seeds`).join(" and ");
  return `Checkpoints are selected on validation, and iteration 0 (the unchanged warm start) is a candidate: ${kept.length ? `fine-tuning never beat the warm start for ${k}, so those seeds report the imitation policy` : "every run selected a fine-tuned checkpoint"}${none.length && kept.length ? `, whereas ${none.length > 1 ? none.slice(0, -1).join(", ") + " and " + none[none.length - 1] : none[0]} selected a fine-tuned checkpoint on every seed` : ""}.`;
}

function R_mpDiscussion(data) {
  const d = paired(data, MLP);
  if (!d) return "";
  if (d[2] < 0) return "Message passing therefore carries useful information beyond the hand-crafted node features, and the machine arcs account for part of it.";
  const g = train(data, "gnn_bc"), m = train(data, "mlp_bc");
  const acc = g && m && g.accuracy_mean && m.accuracy_mean
    ? ` The imitation-only runs point to the cause: GNN-BC fits the expert better (training accuracy ${f1(100 * g.accuracy_mean)}% vs ${f1(100 * m.accuracy_mean)}% for MLP-BC) yet rolls out worse (${f2(mean(data, BC))}% vs ${f2(mean(data, MLPBC))}%), the signature of compounding errors on states the expert never visits (covariate shift) rather than of missing capacity. Removing only the machine arcs moves GNN-BC to ${f2(mean(data, "GNN-BC w/o machine arcs"))}%.` : "";
  const ratio = msAt(data, OURS, "10x10") / msAt(data, MLP, "10x10");
  return `For greedy decoding at the training size this is a negative result for the *graph* part of the method, and we report it as such. The seven node features already encode the quantities a strong rule uses (work remaining, machine load, completion lower bounds), and the machine arcs connect only operations that are already scheduled, so they never show which candidates compete for the same machine.${acc} The GNN also costs ${Number.isFinite(ratio) ? ratio.toFixed(1) + "x" : "more"} the inference time of the MLP. ${genVsMlp(data).majority ? `The graph structure does justify itself once instances grow: on larger instances the GNN is better than the MLP on ${genVsMlp(data).wins} of ${genVsMlp(data).n} groups (Section 6.4).` : "The size-generalisation results (Section 6.4) are where the graph structure would have to justify itself."}`;
}

function R_genDiscussion(data) {
  const lines = [];
  const suites = data.suites.filter((s) => s !== "10x10");
  const wins = suites.filter((s) => cell(data, OURS, s) && mean(data, OURS, s) < mean(data, bestRule(data, s), s));
  lines.push(`Trained only on 10x10, the proposed policy beats the best rule of each group on ${wins.length} of ${suites.length} larger groups (${wins.join(", ") || "none"}).`);
  const big = suites.filter((s) => !wins.includes(s));
  if (big.length) lines.push(`Where it does not, the margins to the best rule are: ${big.map((s) => `${s} ${f2(mean(data, OURS, s) - mean(data, bestRule(data, s), s))} pp (${bestRule(data, s)})`).join("; ")}.`);
  const mlp = suites.filter((s) => cell(data, MLP, s) && mean(data, OURS, s) < mean(data, MLP, s));
  lines.push(`The GNN policy is better than the no-message-passing variant on ${mlp.length} of ${suites.length} groups, so ${mlp.length > suites.length / 2 ? "the graph structure matters more as instances grow" : "the advantage of the graph structure does not grow with size here"}. Gaps on public benchmarks are measured against optimal or best-known values (trivial lower bound for ta71-80), so they can be compared with the published literature, keeping in mind that our training budget is far smaller than in those papers.`);
  return lines.join(" ");
}

function R_robustDiscussion(data) {
  const n = data.noise;
  const deltas = Object.keys(n[OURS]).sort();
  const lo = deltas[0], hi = deltas[deltas.length - 1];
  const inc = (m) => (n[m] ? n[m][hi][0] - n[m][lo][0] : NaN);
  const dt = data.downtime || {};
  const d0 = n[OURS][lo][0], planned = mean(data, OURS);
  const zero = Math.abs(d0 - planned) < 0.005 ? "With exact durations (d = 0) the realised gaps equal the planned ones in Table 5."
    : `With exact durations (d = 0) the realised gap (${f2(d0)}%) is ${d0 < planned ? "slightly below" : "slightly above"} the planned one in Table 5 (${f2(planned)}%), because execution starts every operation as early as its machine order allows.`;
  const cp = inc("CP-SAT (on estimates)"), ours = inc(OURS), fdd = inc("FDD/MWKR");
  const cpAbs = n["CP-SAT (on estimates)"] ? n["CP-SAT (on estimates)"][hi][0] : NaN;
  const judge = cp > Math.max(ours, fdd) ? ` Exact optimisation on wrong data loses the most, while the dispatching policies degrade more gracefully; in absolute terms the CP-SAT plan still remains the best (${f2(cpAbs)}% against ${f2(n[OURS][hi][0])}% for the proposed policy).`
    : " The optimal plan on estimates still degrades no faster than the dispatchers here.";
  return `${zero} At +-${Math.round(100 * hi)}% estimate error the proposed policy's realised gap grows by ${f2(ours)} pp, FDD/MWKR's by ${f2(fdd)} pp, and CP-SAT's plan (optimal for the *estimates*) by ${f2(cp)} pp.${judge} Under unseen machine downtime the policy reaches ${f2((dt[OURS] || [NaN])[0])}% against ${f2((dt["FDD/MWKR"] || [NaN])[0])}% for FDD/MWKR. Downtime appears in the state only indirectly (through machine-ready times and lower bounds), so the policy is not explicitly aware of future windows; adding a downtime feature is a natural extension.`;
}

// -------------------------------------------------------------- discussion
function discussion(data) {
  return [
    P(`**What worked.** (1) Formulating dispatching as a masked MDP over the disjunctive graph gives a policy that is feasible by construction and size-agnostic. (2) Imitating an exact solver is a cheap, strong starting point: 71 s of CP-SAT time buys policies at ${f2(mean(data, BC))}% (GNN-BC) and ${f2(mean(data, MLPBC))}% (MLP-BC), against ${f2(mean(data, bestRule(data)))}% for the best rule. (3) The group-relative advantage ${better(data, GAE) ? "fine-tunes better than a critic with GAE" : "fine-tunes as well as a critic with GAE"} without training a value network.`),
    P(`**Failure cases.** ${R_failure(data)}`),
    P("**Threats to validity.** *Internal:* hyperparameters were set in short pilot runs on the validation set, more for the proposed configuration than for the ablations; the from-scratch ablation had its learning rate raised specifically to give it a fair chance. Five seeds give a coarse estimate of variance. *External:* training and most testing use Taillard's random distribution; real shops have correlated routings, setup times, release dates and due dates. *Construct:* makespan is only one objective. The 15x15/20x20 references are CP-SAT upper bounds, which shrinks all gaps on those sets alike. *Measurement:* runtimes were measured on a shared, loaded machine and are therefore pessimistic."),
    P(`**Computational cost.** Each training run took ${trainRange(data)} on one CPU thread (Table A2). The cost is dominated by the network (every step re-encodes the whole graph, O(N) per layer, so an episode costs O(N^2)), not by the environment; profiling showed 0.3 ms per observation against about 12 ms per batched forward pass. Re-implementing the environment in a compiled language (e.g. Go) was considered and rejected for this reason.${R_device(data)} Incremental re-encoding of only the changed nodes would be the right optimisation for larger instances.`),
    P("**Ethical and safety considerations.** This is an offline, simulated decision-support study. A deployed scheduler affects workers' shifts and workload; learned policies can fail silently on out-of-distribution inputs, so any deployment should keep a feasibility checker (as in our environment) and a fallback rule, and should be monitored. No personal data is involved."),
    P("**Limitations.** Static JSSP only; disruptions are tested, not trained for; no due dates or online job arrivals; imitation uses a fixed expert dataset (no DAgger); the GNN does not see unscheduled machine conflicts explicitly (as in L2D)."),
  ];
}

function R_failure(data) {
  const parts = [];
  const d = paired(data, MLP);
  if (d && d[1] > 0) parts.push(`The identical network without message passing is significantly better on the training size with greedy decoding, so the graph encoder, as designed, does not pay for itself at 10x10${genVsMlp(data).majority ? " (it does on larger instances)" : ""}.`);
  else if (d && d[2] >= 0) parts.push("Message passing did not give a measurable gain over an identical network without edges on the training size.");
  const suites = data.suites.filter((s) => s !== "10x10" && cell(data, OURS, s) && bestRule(data, s));
  const margin = (s) => mean(data, OURS, s) - mean(data, bestRule(data, s), s);
  const worst = suites.sort((a, b) => margin(b) - margin(a))[0];
  if (worst) {
    const r = jh(data) && jh(data).J.rows.find((x) => x.suite === worst);
    parts.push(`Relative to the best rule, the policy trained on 10x10 is weakest on ${worst} (${f2(margin(worst))} pp)${r ? `; after job-heavy fine-tuning it is ${r.after[0] < r.rule ? `ahead by ${f2(r.rule - r.after[0])}` : `behind by ${f2(r.after[0] - r.rule)}`} pp${r.after_minus_rule[1] <= 0 && r.after_minus_rule[2] >= 0 ? ", not a significant difference" : ""} (Section 6.7)` : ""}.`);
  }
  parts.push("In pilot runs, PPO from scratch with a critic and very small learning rates learned too slowly to be useful within the laptop budget (Appendix A).");
  return parts.join(" ");
}

function conclusion(data) {
  return [
    P(`We built a complete, tested and reproducible GNN+RL dispatcher for the JSSP that trains in minutes on a laptop CPU. Warm-starting the policy by imitating CP-SAT optima and fine-tuning it with critic-free group-relative PPO gives ${f2(mean(data, OURS))}% mean optimality gap on unseen 10x10 instances (${f2(mean(data, OURS, "10x10", "sample32"))}% with best-of-32 sampling), ${better(data, bestRule(data)) ? "significantly better than" : "compared with"} the best classical dispatching rule (${bestRule(data)} at ${f2(mean(data, bestRule(data)))}%), and, trained only on 10x10, it ${R_gen(data)}. ${R_jobheavyConclusion(data)}${R_conclusionAblation(data)}`),
    P("**Future work.** (1) Self-improvement loops that imitate the policy's own best samples {corsini2024} or DAgger {ross2011} with CP-SAT as an online expert, to remove the covariate shift of fixed imitation data. (2) Dynamic training environments with stochastic machine breakdowns and job arrivals, with the downtime state exposed as node features, to make the policy truly *self-adaptive*. (3) Explicit edges for unscheduled machine conflicts and attention-based message passing, tested at sizes where the graph should matter most (30x20 and larger). (4) Incremental re-encoding to reduce the per-step cost from O(N) to O(changed nodes)."),
  ];
}

function R_conclusionAblation(data) {
  const parts = [];
  if (better(data, SCRATCH)) parts.push("the imitation warm start is what makes RL practical on a small budget");
  if (better(data, BC)) parts.push("PPO fine-tuning adds a significant improvement over imitation alone");
  if (better(data, GAE)) parts.push("the group-relative advantage beats a learned critic");
  const g = genVsMlp(data);
  const mp = worse(data, MLP) ? (g.majority
      ? `at the training size the same network *without* message passing is significantly better, whereas the GNN generalises better: it beats that network on ${g.wins} of ${g.n} larger groups, so the graph structure pays off where the training distribution ends`
      : "the same network *without* message passing is significantly better at this size, so the graph encoder has not earned its cost here")
    : better(data, MLP) ? "message passing adds a significant gain over strong node features"
    : "message passing adds no significant gain over strong node features at this scale";
  return `The ablations show where the benefit comes from: ${parts.length ? parts.join("; ") : "no single component stands out"}. As for the graph itself, ${mp}. ${worse(data, MLP) && g.majority ? "Why message passing hurts in-distribution but helps out of distribution is the main open question this study leaves; we report it as found." : "We report this as found."}`;
}

function appendixTables(data) {
  const out = [H2("Appendix B. Full results")];
  const suites = data.suites;
  const ms = data.main.map((r) => [r.method, r.mode]);
  const half = Math.ceil(suites.length / 2);
  for (const part of [suites.slice(0, half), suites.slice(half)]) {
    const rows = [["Method", ...part]];
    for (const [m, mode] of ms) {
      rows.push([m + (mode === "greedy" ? "" : " [best of 32]"), ...part.map((s) => txt(data, m, s, mode))]);
    }
    out.push(table(rows, [3.2, ...part.map(() => 1.2)], { fontSize: 14 }));
  }
  out.push(caption("Table A1. Mean +- std (over seeds) optimality gap (%) for every method and test suite."));
  const tr = data.training || [];
  const trows = [["Run group", "Seeds", "Train wall-clock (min)", "Best validation gap (%)", "Mean best step"]];
  for (const t of tr) trows.push([t.label, String(t.n_seeds), `${f1(t.minutes_mean)} +- ${f1(t.minutes_std)}`,
    `${f2(t.best_val_gap_mean)} +- ${f2(t.best_val_gap_std)}`, f1(t.best_step_mean)]);
  out.push(table(trows, [3.4, 0.8, 1.7, 1.9, 1.3], { fontSize: 16 }));
  out.push(caption("Table A2. Training runs (wall-clock on the shared machine; best step = BC epoch or PPO iteration of the selected checkpoint)."));
  const s = jh(data);
  if (s) {
    out.push(R_jobheavyDetails(s));
    const jrows = [["Group", "Jobs / machine", "Before (%)", "After (%)", "After - before (pp, 95% CI)", "Best rule (%)", "After - rule (pp, 95% CI)"]];
    for (const r of s.J.rows) {
      jrows.push([r.suite, r.ratio === null ? "mixed" : r.ratio.toFixed(2), `${f2(r.before[0])} +- ${f2(r.before[1])}`,
        `${f2(r.after[0])} +- ${f2(r.after[1])}`, jhCI(r.after_minus_before), `${r.best_rule} ${f2(r.rule)}`, jhCI(r.after_minus_rule)]);
    }
    out.push(table(jrows, [1.4, 1.0, 1.3, 1.3, 1.9, 1.5, 1.9], { fontSize: 14 }));
    out.push(caption("Table A3. Job-heavy fine-tuning extension (Section 6.7): gap with greedy decoding before and after, and paired differences over the instances of each group (seed-averaged per instance; negative = after is better)."));
    if (s.J.control_label) {
      const crows = [["Group", "Control (%)", "Control - before (pp, 95% CI)", "Job-heavy - control (pp, 95% CI)"]];
      for (const r of s.J.rows.filter((x) => x.control)) {
        crows.push([r.suite, `${f2(r.control[0])} +- ${f2(r.control[1])}`, jhCI(r.control_minus_before), jhCI(r.after_minus_control)]);
      }
      out.push(table(crows, [1.6, 1.6, 2.4, 2.4], { fontSize: 14 }));
      out.push(caption("Table A4. Control for the extension: the same 40 extra PPO iterations from the same checkpoints on 10x10 instances, with the same job-heavy checkpoint selection (negative = the first method is better)."));
    }
  }
  return out;
}

// ------------------------------------------------ extension: job-heavy fine-tuning
const jhCI = (d) => `${f2(d[0])} [${f2(d[1])}, ${f2(d[2])}]`;
const joinAnd = (xs) => (xs.length <= 1 ? xs[0] || "" : `${xs.slice(0, -1).join(", ")} and ${xs[xs.length - 1]}`);

function jh(data) {
  const J = data.jobheavy;
  if (!J || !J.rows || !J.rows.length) return null;
  const larger = J.rows.filter((r) => r.suite !== "10x10");
  const heavy = J.rows.filter((r) => r.ratio !== null && r.ratio >= 2.5);
  return {
    J, larger, heavy,
    winsBefore: larger.filter((r) => r.before[0] < r.rule),
    winsAfter: larger.filter((r) => r.after[0] < r.rule),
    improved: J.rows.filter((r) => r.after_minus_before[2] < 0),
    hurt: J.rows.filter((r) => r.after_minus_before[1] > 0),
    heavyImproved: heavy.filter((r) => r.after_minus_before[2] < 0),
    heavyWins: heavy.filter((r) => r.after[0] < r.rule),
    heavySigWins: heavy.filter((r) => r.after_minus_rule[2] < 0),
    home: J.rows.find((r) => r.suite === "10x10"),
    // Control: the same 40 extra iterations on 10x10 (separates the training shapes from training longer).
    heavyCtrl: heavy.filter((r) => r.control),
    heavyBeatsCtrl: heavy.filter((r) => r.control && r.after_minus_control[2] < 0),
  };
}


function jhCount(before, after, total) {
  if (after === before) return `leaves the number of larger groups on which the policy beats the best rule unchanged at ${after} of ${total}`;
  return `${after > before ? "raises" : "lowers"} the number of larger groups on which the policy beats the best rule from ${before} to ${after} of ${total}`;
}

function jhMinutes(J) {
  return J.training ? `about ${Math.round(J.training.minutes_mean)} min` : "about half an hour";
}

// Groups the fine-tune made significantly worse, e.g. " at a cost of 0.64-1.65 pp on 4 groups (10x10, ...)".
function jhCostRange(s) {
  const d = s.hurt.map((r) => r.after_minus_before[0]);
  return `${f2(Math.min(...d))}-${f2(Math.max(...d))} pp`;
}
function jhCost(s) {
  if (!s.hurt.length) return "";
  return ` at a cost of ${jhCostRange(s)} on ${s.hurt.length} ${s.hurt.every((r) => r.ratio === 1) ? "square " : ""}group${s.hurt.length > 1 ? "s" : ""} (${joinAnd(s.hurt.map((r) => r.suite))})`;
}

function R_jobheavyAbstract(data) {
  const s = jh(data);
  if (!s) return "";
  const gain = s.heavyImproved.length
    ? `significantly improves ${allOf(s.heavyImproved.length, s.heavy.length)} job-heavy Taillard groups`
    : `does not significantly improve the ${s.heavy.length} job-heavy Taillard groups`;
  return ` A follow-up PPO fine-tune on job-heavy instances (${jhMinutes(s.J)} per run) ${gain} and ${jhCount(s.winsBefore.length, s.winsAfter.length, s.larger.length)},${jhCost(s)}.`;
}

function R_jobheavyConclusion(data) {
  const s = jh(data);
  if (!s) return "";
  const closed = s.heavy.length && s.heavyWins.length === s.heavy.length;
  return `Its weakness on job-heavy instances ${s.heavyImproved.length === s.heavy.length && s.heavy.length
    ? `is largely a training-distribution effect: continuing PPO on job-heavy 10-machine instances, with no new expert data, significantly improves every job-heavy Taillard group${closed ? ` and puts the policy ahead of the best rule on all of them${s.heavySigWins.length < s.heavy.length ? ` (significantly on ${s.heavySigWins.length})` : ""}` : `, although the rules stay ahead on ${joinAnd(s.heavy.filter((r) => r.after[0] >= r.rule).map((r) => r.suite))}`}${s.hurt.length ? `; the specialised policy loses accuracy on square instances, so mixed-shape training is the next step` : ""}`
    : s.heavyImproved.length ? `is only partly a training-distribution effect: job-heavy fine-tuning significantly improves ${joinAnd(s.heavyImproved.map((r) => r.suite))} but not the other job-heavy groups`
    : "is not explained by the training distribution alone: job-heavy fine-tuning did not significantly improve those groups"}. `;
}

const allOf = (k, n) => (k === n ? `all ${n}` : `${k} of ${n}`);

function R_jobheavySection(data) {
  const s = jh(data);
  if (!s) return [];
  const { J } = s;
  const out = [H2("6.7 Extension: fine-tuning on job-heavy instances")];
  out.push(P(`Section 6.4 locates the policy's weakness in groups with 2.5 or more jobs per machine, a ratio it never saw in training. We therefore continued PPO from each seed's policy with the unchanged recipe for 40 iterations on random **job-heavy** instances (20x10, 30x10, 40x10 and 50x10 in rotation, so only the job/machine ratio changes), selecting checkpoints on 64 job-heavy validation instances.${s.heavyCtrl.length ? " A **control** spends the same 40 iterations on 10x10 instances with the same selection, to separate the training shapes from training longer." : ""} No expert data is needed at the new sizes, because the group advantage only compares the policy's own samples; a run took ${jhMinutes(J)} (details in Appendix B).`));
  const heavyTxt = s.heavy.map((r) => `${r.suite} ${f2(r.before[0])}% -> ${f2(r.after[0])}% (best rule ${r.best_rule} ${f2(r.rule)}%)`).join("; ");
  const parts = [];
  parts.push(`Fine-tuning ${s.heavyImproved.length ? `significantly improves ${allOf(s.heavyImproved.length, s.heavy.length)} job-heavy Taillard groups` : "does not significantly improve the job-heavy Taillard groups"} (Figure 8, Table A3): ${heavyTxt}.`);
  parts.push(`It ${jhCount(s.winsBefore.length, s.winsAfter.length, s.larger.length)}${s.heavyWins.length ? ` (on the job-heavy groups significantly so on ${allOf(s.heavySigWins.length, s.heavy.length)})` : ""}.`);
  if (s.heavyCtrl.length) {
    const ctrlGain = s.heavyCtrl.filter((r) => r.control_minus_before[2] < 0).length;
    const gains = s.heavyCtrl.map((r) => -r.control_minus_before[0]);
    const margins = s.heavyCtrl.map((r) => -r.after_minus_control[0]);
    const all = s.heavyBeatsCtrl.length === s.heavyCtrl.length;
    parts.push(`${ctrlGain ? `The control improves the same groups too (by ${f2(Math.min(...gains))}-${f2(Math.max(...gains))} pp), but` : "The control does not significantly improve them, and"} the job-heavy fine-tune is significantly better than the control on ${allOf(s.heavyBeatsCtrl.length, s.heavyCtrl.length)}${s.heavyBeatsCtrl.length ? `, by ${f2(Math.min(...margins))}-${f2(Math.max(...margins))} pp` : ""}, so ${all ? (ctrlGain ? "most of the gain comes from the training shapes rather than from the extra training" : "the gain comes from the training shapes") : "the training shapes explain only part of the gain"}.`);
  }
  const ctrlOk = !s.heavyCtrl.length || s.heavyBeatsCtrl.length === s.heavyCtrl.length;
  if (s.heavy.length && s.heavyImproved.length === s.heavy.length && ctrlOk) {
    parts.push("Training used only 10-machine instances of at most 50 jobs, yet the gains carry over to groups with 15 or 20 machines and up to 100 jobs, so the failure in Section 6.4 is mainly a matter of the training distribution rather than of the architecture.");
  } else if (!s.heavyImproved.length) {
    parts.push("The failure in Section 6.4 is therefore not explained by the training distribution alone; we report this negative result as found.");
  }
  if (s.hurt.length) {
    const ctrlNoLoss = s.hurt.every((r) => r.control && r.control_minus_before[1] <= 0);
    parts.push(`The price is specialisation: the policy got significantly worse on ${joinAnd(s.hurt.map((r) => r.suite))} (by ${jhCostRange(s)})${ctrlNoLoss ? ", where the control shows no significant loss" : ""}, so training on a mixture of square and job-heavy shapes from the start is the natural next step.`);
  } else if (s.home) {
    parts.push(`On the 10x10 training size the change is ${jhCI(s.home.after_minus_before)} pp, so there is no measurable forgetting.`);
  }
  out.push(P(parts.join(" ")));
  out.push(...figure("figures/jobheavy.png", 560, "Figure 8. Gap per test group before (blue) and after (orange) job-heavy fine-tuning (mean +- std over 5 seeds, greedy decoding). The dash marks the best dispatching rule of each group; shaded groups are those where the 10x10 policy was significantly worse than that rule."));
  return out;
}

// Appendix B: the extension's setup details, kept out of the page-limited body.
function R_jobheavyDetails(s) {
  const { J } = s;
  const vi = J.val_gap_init, vb = J.val_gap_best, cb = J.control_val_gap_best;
  return P(`**Job-heavy extension (Section 6.7).** Training shapes rotate per iteration (one shape per batch, since a batch must share a shape); all other PPO settings equal the proposed configuration. Validation: 16 instances each of 20x10, 30x10, 40x10 and 50x10 (seeds 1210, 1310, 1410, 1510) with CP-SAT references at a 5 s limit, ${J.val_optimal} of ${J.val_instances} proven optimal; checkpoints are selected by mean gap because the shapes differ, and iteration 0 is a candidate. Minibatches are split into chunks of at most 250k graph nodes and the gradients accumulated, which bounds memory and leaves the update unchanged (a unit test checks this). The mean validation gap fell from ${f2(vi[0])} +- ${f2(vi[1])}% (unchanged policy) to ${f2(vb[0])} +- ${f2(vb[1])}%${cb ? ` (control: ${f2(cb[0])} +- ${f2(cb[1])}%)` : ""}. The runs used one CPU thread each, five seeds plus the control in parallel. Tables A3 and A4 give the per-group results with paired 95% bootstrap CIs.`);
}

function R_device(data) {
  const d = data.device_bench;
  if (!d) return "";
  const rng = (xs) => `${Math.min(...xs).toFixed(2)}-${Math.max(...xs).toFixed(2)}`;
  return ` We also benchmarked the Apple-GPU (MPS) backend for a PPO update: it processed ${rng(d.mps)} M nodes/s against ${rng(d.cpu)} M on the CPU (best thread count) at every size from ${d.sizes[0]} to ${d.sizes[d.sizes.length - 1]}, because the 32-wide network is dominated by gathers and normalisation rather than matrix products; all training therefore uses the CPU.`;
}

function jhDataRows(data) {
  const s = jh(data);
  if (!s) return [];
  return [["Training stream (Section 6.7)", "20x10 ... 50x10", "4 new instances / PPO iteration", "[run seed, 0x5EED]", "none (RL)"],
    ["Validation (Section 6.7)", "20x10 ... 50x10", `4 x 16`, "1210 / 1310 / 1410 / 1510", `CP-SAT 5 s, ${s.J.val_optimal}/${s.J.val_instances} proven optimal`]];
}

module.exports = { jhDataRows, abstract, refNote, hardware, resultsSections, discussion, conclusion, references: bibliography,
  appendixTables };
