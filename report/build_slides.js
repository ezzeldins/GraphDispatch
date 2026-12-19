// Builds report/GraphDispatch_Slides.pptx (12 slides, speaker notes) from results/report_data.json + figures/.
// Usage: node report/build_slides.js
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("./vendor/apply_theme.js");

const ROOT = path.resolve(__dirname, "..");
const data = JSON.parse(fs.readFileSync(process.env.REPORT_DATA || path.join(ROOT, "results/report_data.json"), "utf8"));
const OUT = process.env.SLIDES_OUT || path.join(ROOT, "report/GraphDispatch_Slides.pptx");

const THEME = {
  name: "GraphDispatch", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1B2430", lt1: "FFFFFF", dk2: "0E3B43", lt2: "EEF4F4", accent1: "0F7C80", accent2: "F2A541",
    accent3: "257DE0", accent4: "8A9BA8", accent5: "E4572E", accent6: "6A4CE2", hlink: "257DE0", folHlink: "6A4CE2" },
};
const HEX = THEME.colors;

// ------------------------------------------------------------ data access
const OURS = "GNN-BC+PPO (ours)", BC = "GNN-BC (imitation only)", MLP = "MLP-BC+PPO (no message passing)";
const JOB = "GNN-BC+PPO w/o machine arcs", GAE = "GNN-BC+PPO w/ critic+GAE", SCRATCH = "GNN-PPO from scratch";
const RULES = ["FDD/MWKR", "MWKR", "MOR", "FIFO", "SPT", "Random"];
const row = (m, mode = "greedy") => data.main.find((r) => r.method === m && r.mode === mode);
const gap = (m, s = "10x10", mode = "greedy") => { const r = row(m, mode); return r && r.cells[s] ? r.cells[s][0] : NaN; };
const sd = (m, s = "10x10", mode = "greedy") => { const r = row(m, mode); return r && r.cells[s] ? r.cells[s][1] : NaN; };
const f1 = (x) => (Number.isFinite(x) ? x.toFixed(1) : "-");
const f2 = (x) => (Number.isFinite(x) ? x.toFixed(2) : "-");
const bestRule = (s = "10x10") => RULES.filter((r) => Number.isFinite(gap(r, s))).sort((a, b) => gap(a, s) - gap(b, s))[0];
const paired = (o) => (data.paired_10x10 || {})[o];
const better = (o) => { const d = paired(o); return !!d && d[2] < 0; }; // ours significantly better
const worse = (o) => { const d = paired(o); return !!d && d[1] > 0; };  // ours significantly worse
const MLPBC = "MLP-BC (imitation only)", JOBBC = "GNN-BC w/o machine arcs";
const larger = () => (data.suites || []).filter((s) => s !== "10x10" && Number.isFinite(gap(OURS, s)));
const winsOver = (other) => larger().filter((s) => Number.isFinite(gap(other, s)) && gap(OURS, s) < gap(other, s)).length;
const winsOverRule = () => larger().filter((s) => gap(OURS, s) < gap(bestRule(s), s)).length;
const trainMin = (name) => { const t = (data.training || []).find((x) => x.name === name); return t ? t.minutes_mean : NaN; };

// ---------------------------------------------------------------- deck
const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "GraphDispatch: Graph RL for Job-Shop Scheduling";
pres.author = "Ezzeldin Salah";
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "GD Title", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.35, w: 8.8, h: 1.5, fontSize: 38, bold: true, align: "left",
      color: C.background1, fontFace: THEME.headFontFace, valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.05, w: 8.8, h: 1.6, fontSize: 16,
      color: C.background2, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "GD Content", background: { color: C.background1 },
  margin: [0.5, 0.5, 0.5, 0.5],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.28, w: 9.0, h: 0.72, fontSize: 28, bold: true, align: "left",
      color: C.text2, fontFace: THEME.headFontFace, valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "GraphDispatch  |  Graph RL for job-shop scheduling", options: { x: 0.5, y: 5.2, w: 6, h: 0.3,
      fontSize: 9, color: C.accent4, margin: 0 } } },
  ],
  slideNumber: { x: 9.0, y: 5.2, w: 0.5, h: 0.3, fontSize: 9, color: C.accent4, align: "right" },
});

let sectionName = null;
function slide(master, section, title) {
  if (section !== sectionName) { pres.addSection({ title: section }); sectionName = section; }
  const s = pres.addSlide({ masterName: master, sectionTitle: section });
  if (title) s.addText(title, { placeholder: "title" });
  return s;
}
const text = (s, t, o) => s.addText(t, { isTextBox: true, margin: 0, fontSize: 14, color: C.text1, valign: "top", ...o });
function card(s, x, y, w, h, name, fill = C.background2) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.08,
    objectName: name });
}
function badge(s, x, y, label, fill = C.accent1, d = 0.42) {
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill }, objectName: `badge ${label}` });
  s.addText(label, { isTextBox: true, x, y, w: d, h: d, align: "center", valign: "middle", fontSize: 13, bold: true,
    color: C.background1, margin: 0 });
}
function image(s, rel, x, y, w, alt) {
  const file = path.join(ROOT, rel);
  if (!fs.existsSync(file)) { text(s, `[missing ${rel}]`, { x, y, w, h: 0.4 }); return; }
  const b = fs.readFileSync(file);
  const h = (w * b.readUInt32BE(20)) / b.readUInt32BE(16);
  s.addImage({ path: file, x, y, w, h, altText: alt });
  return h;
}

// 1 ----------------------------------------------------------- title
{
  const s = slide("GD Title", "Introduction");
  s.addText("GraphDispatch: Graph RL for Job-Shop Scheduling on a Laptop Budget", { placeholder: "title" });
  s.addText([
    { text: "GNN + PPO dispatcher, warm-started by imitating an exact solver", options: { breakLine: true } },
    { text: "Ezzeldin Salah  |  Project 2: Self-Adaptive Graph RL for Dynamic Job-Shop Scheduling  |  20 Dec 2026", options: { fontSize: 13 } },
  ], { placeholder: "body" });
  s.addNotes("Introduce yourself and the project. One sentence: I built a graph neural network policy that schedules jobs on machines, trained with imitation of an exact solver plus PPO, entirely on a laptop CPU, and evaluated it against classical rules, an exact solver and controlled ablations.");
}

// 2 ------------------------------------------------------- motivation
{
  const s = slide("GD Content", "Introduction", "Why job-shop scheduling, and what we ask");
  const br = bestRule();
  const stats = [
    ["NP-hard", "minimise makespan of n jobs on m machines; exact search explodes with size"],
    [`${f1(gap(br))}%`, `best classical rule (${br}) above optimal on our 10x10 test set`],
    ["minutes", "training budget per run on an Apple M3 CPU; no GPU"],
  ];
  stats.forEach(([big, small], i) => {
    const y = 1.25 + i * 1.25;
    card(s, 0.5, y, 3.9, 1.05, `stat ${i}`);
    text(s, big, { x: 0.7, y: y + 0.1, w: 3.5, h: 0.5, fontSize: 26, bold: true, color: C.accent1, fontFace: THEME.headFontFace });
    text(s, small, { x: 0.7, y: y + 0.6, w: 3.5, h: 0.4, fontSize: 11, color: C.text1 });
  });
  const rqs = [
    "Does GNN+RL beat classical dispatching rules on unseen instances?",
    "Does message passing on the disjunctive graph beat node features alone?",
    "What does RL add over imitating an exact solver, on a tiny budget?",
    "Does it generalise to larger instances and survive noise and downtime?",
  ];
  text(s, "Research questions", { x: 4.9, y: 1.2, w: 4.6, h: 0.4, fontSize: 16, bold: true, color: C.text2 });
  rqs.forEach((q, i) => {
    const y = 1.75 + i * 0.82;
    badge(s, 4.9, y, `${i + 1}`);
    text(s, q, { x: 5.45, y: y - 0.02, w: 4.05, h: 0.7, fontSize: 13 });
  });
  s.addNotes(`JSSP: every job is a fixed sequence of operations, each on one machine; a machine runs one operation at a time; we minimise the finish time of the last job. It is strongly NP-hard, so industry uses dispatching rules, which on our test set are ${f1(gap(br))}% above optimal at best. Exact CP-SAT is optimal for 10x10 but does not scale. Four research questions; the ablations answer RQ2 and RQ3 directly.`);
}

// 3 ------------------------------------------------------------- graph
{
  const s = slide("GD Content", "Method", "The state is a disjunctive graph");
  image(s, "figures/disjunctive_graph.png", 0.45, 1.15, 5.3, "Disjunctive graph of a 3x3 instance mid-episode");
  const items = [
    ["Nodes", "the n x m operations (job-major ids)"],
    ["Job arcs", "fixed precedence O(j,i) -> O(j,i+1)"],
    ["Machine arcs", "added as ops are scheduled, in start-time order"],
    ["Features (7)", "scheduled, completion lower bound, duration, job work left, machine load left, candidate, machine ready time"],
    ["Scale-free", "normalised by the trivial lower bound Z: one network, any size"],
  ];
  let y = 1.15;
  items.forEach(([k, v]) => {
    text(s, k, { x: 6.0, y, w: 3.5, h: 0.28, fontSize: 13, bold: true, color: C.accent1 });
    const h = v.length > 90 ? 0.62 : v.length > 45 ? 0.45 : 0.26;
    text(s, v, { x: 6.0, y: y + 0.29, w: 3.5, h, fontSize: 11.5 });
    y += 0.29 + h + 0.1;
  });
  s.addNotes("This is the key representation. Each node is an operation. Solid arcs are job precedence and never change. Dashed arcs are machine order and appear as we schedule; this is the dynamic part of the graph. Thick rings are candidates: the next operation of each unfinished job, so the action set has at most n elements. Every feature is divided by the trivial lower bound so that the same weights work on 10x10 and 100x20.");
}

// 4 ------------------------------------------------------- architecture
{
  const s = slide("GD Content", "Method", "Architecture: O(N) graph encoder + masked policy");
  const boxes = [
    ["Disjunctive graph", "N ops x 7 features"],
    ["3 x relation-typed GIN", "job arcs: tensor shift\nmachine arcs: gather"],
    ["Candidate scorer", "MLP([h_op || mean h])"],
    ["Masked softmax", "finished jobs -> logit -1e9"],
    ["Environment", "left-shift insertion\nreward = -dLB / Z"],
  ];
  const w = 1.66, gapX = 0.17, y = 1.45, h = 1.35;
  boxes.forEach(([t, sub], i) => {
    const x = 0.5 + i * (w + gapX);
    card(s, x, y, w, h, `stage ${t}`, i === 1 ? C.accent1 : C.background2);
    const ink = i === 1 ? C.background1 : C.text2;
    text(s, t, { x: x + 0.1, y: y + 0.12, w: w - 0.2, h: 0.5, fontSize: 13, bold: true, color: ink, align: "center" });
    text(s, sub, { x: x + 0.1, y: y + 0.62, w: w - 0.2, h: 0.65, fontSize: 11, color: i === 1 ? C.background1 : C.text1, align: "center" });
    if (i < boxes.length - 1) {
      s.addShape(pres.shapes.RIGHT_ARROW, { x: x + w + 0.02, y: y + h / 2 - 0.09, w: 0.13, h: 0.18,
        fill: { color: C.accent4 }, line: { color: C.accent4 }, objectName: `arrow ${i}` });
    }
  });
  text(s, "next state (machine arcs re-linked)  <-  loop for n x m steps", { x: 0.5, y: 2.95, w: 9.0, h: 0.3, fontSize: 11,
    color: C.accent4, align: "center", italic: true });
  const chips = [["22,274", "parameters (hidden 32)"], ["any n x m", "same weights, no padding"], ["O(N)", "per layer: max degree 2 per relation"], ["0.3 ms", "per observation; the NN dominates cost"]];
  chips.forEach(([big, small], i) => {
    const x = 0.5 + i * 2.3;
    card(s, x, 3.45, 2.1, 1.35, `chip ${i}`);
    text(s, big, { x: x + 0.15, y: 3.57, w: 1.8, h: 0.5, fontSize: 22, bold: true, color: C.accent1, fontFace: THEME.headFontFace });
    text(s, small, { x: x + 0.15, y: 4.1, w: 1.8, h: 0.6, fontSize: 11 });
  });
  s.addNotes("Pipeline left to right. The key engineering point: each operation has at most one job predecessor and successor and at most one machine predecessor and successor. So instead of an adjacency matrix, job messages are tensor shifts and machine messages are a single gather, which is O(N) per layer. The layer is GIN-style with a separate input block per relation, like R-GCN, plus a residual and LayerNorm. Turning a relation off feeds zeros, so the ablations have the exact same parameter count. Profiling showed the environment takes 0.3 ms per step and the network dominates, which is also why I did not rewrite the environment in Go.");
}

// 5 ------------------------------------------------------------- MDP
{
  const s = slide("GD Content", "Method", "MDP: state, action, reward, constraints");
  const cells = [
    ["State", "disjunctive graph + 7 node features of the partial schedule"],
    ["Action", "pick a job; its next op starts at the earliest feasible time (fills idle gaps)"],
    ["Constraints", "finished jobs masked, so every action is feasible; no penalty terms needed"],
    ["Reward", "r = (LB_t - LB_t+1) / Z; the return telescopes to (LB_0 - Cmax) / Z: minus the makespan, plus a constant"],
    ["Transition", "deterministic; update machine timeline, arcs and lower bounds"],
    ["Episode", "n x m steps, gamma = 1; exact synthetic simulator, 26 unit tests"],
  ];
  cells.forEach(([k, v], i) => {
    const col = i % 3, r = Math.floor(i / 3);
    const x = 0.5 + col * 3.05, y = 1.2 + r * 1.95;
    card(s, x, y, 2.85, 1.75, `mdp ${k}`);
    badge(s, x + 0.18, y + 0.2, `${i + 1}`, C.accent1, 0.38);
    text(s, k, { x: x + 0.68, y: y + 0.22, w: 2.0, h: 0.36, fontSize: 15, bold: true, color: C.text2 });
    text(s, v, { x: x + 0.18, y: y + 0.72, w: 2.5, h: 0.95, fontSize: 12 });
  });
  s.addNotes("The reward is the decrease of the makespan lower bound, normalised. It telescopes, so the total return equals minus the final makespan plus a constant: no reward hacking is possible and the scale is the same for any instance size. Feasibility is guaranteed by masking finished jobs, and insertion never moves already-scheduled operations. The test suite checks feasibility with an independent checker, the telescoping identity, and that CP-SAT finds the known optimum of ft06 (55).");
}

// 6 ---------------------------------------------------------- training
{
  const s = slide("GD Content", "Method", "Training recipe: imitate, then improve with PPO");
  const stages = [
    ["1", "Behaviour cloning", ["400 random 10x10 instances solved to proven optimality by CP-SAT (71 s)",
      "replay optimal start order -> 40,000 labelled states", `cross-entropy, 8 epochs (~${f1(trainMin("gnn_bc"))} min)`]],
    ["2", "PPO fine-tuning", ["per iteration: 4 new instances x 8 sampled schedules",
      "advantage A_k = mean group makespan - C_k (no critic)", `clipped PPO, 40 iterations (~${f1(trainMin("gnn_bc_ppo"))} min)`]],
  ];
  stages.forEach(([n, t, lines], i) => {
    const x = 0.5 + i * 4.65;
    card(s, x, 1.2, 4.35, 2.55, `stage ${n}`);
    badge(s, x + 0.2, 1.38, n, i === 0 ? C.accent2 : C.accent1, 0.45);
    text(s, t, { x: x + 0.8, y: 1.42, w: 3.4, h: 0.4, fontSize: 17, bold: true, color: C.text2 });
    text(s, lines.map((l, k) => ({ text: l, options: { bullet: { indent: 12 }, breakLine: k < lines.length - 1 } })),
      { x: x + 0.25, y: 2.0, w: 3.9, h: 1.65, fontSize: 12.5, paraSpaceAfter: 4 });
  });
  text(s, [
    { text: "Why this works on a laptop: ", options: { bold: true, color: C.accent1 } },
    { text: "the warm start skips re-learning what rules already know, and the group baseline gives low-variance advantages from iteration 1 because instance difficulty cancels inside a group (POMO / GRPO idea)." },
  ], { x: 0.5, y: 4.0, w: 9.0, h: 0.85, fontSize: 13 });
  s.addNotes("Stage 1: CP-SAT gives optimal schedules; replaying operations in order of their start times reproduces the optimum, which gives exact labels. Stage 2: PPO with a group-relative advantage: sample 8 schedules of the same instance and reward each by how much better than the group mean it is. No critic is needed, which matters because a fresh critic after BC is pure noise. Pilot runs: PPO from scratch with a critic barely moved in the same budget.");
}

// 7 ----------------------------------------------------------- setup
{
  const s = slide("GD Content", "Experiments", "Experimental setup and baselines");
  const groups = [
    ["Classical rules", "SPT, MWKR, MOR, FIFO, FDD/MWKR, Random (same environment)"],
    ["Exact reference", "CP-SAT: optimal on all 10x10 sets; 20 s upper bounds on 15x15 and 20x20"],
    ["GNN, no RL", "GNN-BC: imitation only"],
    ["RL, no GNN", "MLP-BC+PPO: identical network and parameters, all edges removed"],
    ["Ablations", "w/o machine arcs  |  critic + GAE  |  PPO from scratch"],
  ];
  groups.forEach(([k, v], i) => {
    const y = 1.2 + i * 0.73;
    card(s, 0.5, y, 5.4, 0.62, `baseline ${k}`);
    text(s, k, { x: 0.65, y: y + 0.12, w: 1.6, h: 0.4, fontSize: 12.5, bold: true, color: C.accent1 });
    text(s, v, { x: 2.3, y: y + 0.12, w: 3.5, h: 0.45, fontSize: 11.5 });
  });
  const proto = ["5 seeds per learned variant; mean +- std over seeds", "disjoint generator seeds: train / val / test / expert",
    "100 unseen 10x10 test instances, all proven optimal", "generalisation: 15x15, 20x20, Taillard ta01-80 (to 100x20), 81 OR-Lib classics",
    "robustness: +-10-30% duration error; unseen machine downtime", "paired 95% bootstrap CIs on per-instance gaps"];
  text(s, "Protocol", { x: 6.2, y: 1.2, w: 3.3, h: 0.35, fontSize: 15, bold: true, color: C.text2 });
  text(s, proto.map((l, k) => ({ text: l, options: { bullet: { indent: 12 }, breakLine: k < proto.length - 1 } })),
    { x: 6.2, y: 1.6, w: 3.3, h: 3.4, fontSize: 12, paraSpaceAfter: 5 });
  s.addNotes("Every baseline the assignment asks for is here: a heuristic baseline, an RL baseline without a GNN encoder, a GNN baseline without RL, the proposed method, and three ablations. Fairness: all rules and policies use the same schedule builder, the same budget for every PPO variant, and model selection on validation only.");
}

// 8 ----------------------------------------------------- main results
{
  const s = slide("GD Content", "Results", "Main result on unseen 10x10 instances");
  const items = [[`${OURS.replace(" (ours)", "")} [best of 32]`, gap(OURS, "10x10", "sample32"), HEX.accent3],
    [OURS.replace(" (ours)", " (ours)"), gap(OURS), HEX.accent3], [BC, gap(BC), "A8B4BD"], [MLP.replace(" (no message passing)", ""), gap(MLP), "A8B4BD"],
    ...RULES.map((r) => [r, gap(r), "A8B4BD"])].filter((x) => Number.isFinite(x[1]));
  s.addChart(pres.charts.BAR, [{ name: "gap", labels: items.map((x) => x[0]), values: items.map((x) => +x[1].toFixed(2)) }], {
    x: 0.4, y: 1.1, w: 5.9, h: 3.95, barDir: "bar", chartColors: items.map((x) => x[2]),
    catAxisOrientation: "maxMin", catAxisLabelFontSize: 10, catAxisLabelColor: "1B2430", catAxisLabelFontFace: "+mn-lt",
    valAxisLabelFontSize: 9, valAxisLabelColor: "8A9BA8", valAxisLabelFontFace: "+mn-lt", valGridLine: { color: "E6E6E6", size: 0.5 },
    catGridLine: { style: "none" }, showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 9, dataLabelFormatCode: "0.0",
    dataLabelColor: "1B2430", dataLabelFontFace: "+mn-lt", showLegend: false, barGapWidthPct: 45,
    showTitle: true, title: "Optimality gap (%), lower is better", titleFontSize: 11, titleColor: "1B2430", titleFontFace: "+mn-lt",
    valAxisTitle: "", showValAxisTitle: false,
  });
  const br = bestRule();
  card(s, 6.55, 1.15, 2.95, 1.75, "stat ours");
  text(s, `${f1(gap(OURS))}%`, { x: 6.75, y: 1.25, w: 2.6, h: 0.75, fontSize: 40, bold: true, color: C.accent3, fontFace: THEME.headFontFace });
  text(s, `GNN-BC+PPO greedy (+-${f2(sd(OURS))} over 5 seeds)`, { x: 6.75, y: 2.05, w: 2.6, h: 0.7, fontSize: 12 });
  card(s, 6.55, 3.1, 2.95, 1.75, "stat rule");
  text(s, `${f1(gap(br))}%`, { x: 6.75, y: 3.2, w: 2.6, h: 0.75, fontSize: 40, bold: true, color: C.accent4, fontFace: THEME.headFontFace });
  const d = paired(br);
  text(s, `best rule (${br}); paired diff ${d ? f2(d[0]) : "-"} pp, 95% CI [${d ? f2(d[1]) : "-"}, ${d ? f2(d[2]) : "-"}]`, { x: 6.75, y: 4.0, w: 2.6, h: 0.8, fontSize: 12 });
  s.addNotes(`Headline: ${f2(gap(OURS))}% greedy and ${f2(gap(OURS, "10x10", "sample32"))}% best-of-32, against ${f2(gap(br))}% for the best rule ${br}. The confidence interval is a paired bootstrap over the 100 test instances. Greedy inference costs ${f1((row(OURS) || {}).ms_10x10)} ms per instance on the shared machine, versus CP-SAT's ${f1(data.cpsat_ms_10x10)} ms to prove optimality at this small size. Point out that a random dispatcher is ${f1(gap("Random"))}%, so rules already capture a lot.`);
}

// 9 --------------------------------------------------------- ablations
{
  const s = slide("GD Content", "Results", "Ablations: what actually matters");
  const rowsA = [["Variant (10x10, greedy)", "Gap %", "Ours minus variant (95% CI)"]];
  for (const m of [OURS, BC, MLP, MLPBC, JOB, JOBBC, GAE, SCRATCH]) {
    if (!row(m)) continue;
    const d = paired(m);
    rowsA.push([m, `${f2(gap(m))} +- ${f2(sd(m))}`, m === OURS ? "-" : d ? `${f2(d[0])} [${f2(d[1])}, ${f2(d[2])}]` : "-"]);
  }
  s.addTable(rowsA.map((r, i) => r.map((c) => ({ text: c, options: { bold: i === 0 || i === 1, fill: { color: i === 0 ? "DCE6F1" : i === 1 ? "EEF5FC" : "FFFFFF" } } }))), {
    x: 0.5, y: 1.2, w: 5.5, colW: [2.6, 1.15, 1.75], fontSize: 10.5, color: "1B2430", border: { type: "solid", pt: 0.5, color: "BFBFBF" },
    rowH: 0.34, valign: "middle", margin: 0.05 });
  image(s, "figures/learning_curves_slide.png", 6.25, 1.1, 3.25, "PPO learning curves");
  text(s, "Negative = ours better. CI excludes 0 = significant.", { x: 0.5, y: 4.45, w: 5.5, h: 0.3, fontSize: 10, color: C.accent4, italic: true });
  const mpNote = worse(MLP) ? "The MLP without message passing is significantly better: say it plainly. The features already carry what rules use, and the GNN imitates better but rolls out worse (covariate shift)."
    : better(MLP) ? "Message passing helps significantly over the same network without edges."
    : "The interval contains zero: message passing did not significantly help at this size.";
  const genNote = ` On larger instances the order flips: the GNN beats the MLP on ${winsOver(MLP)} of ${larger().length} groups, and with best-of-32 it is also better at 10x10 (${f2(gap(OURS, "10x10", "sample32"))}% vs ${f2(gap(MLP, "10x10", "sample32"))}%).`;
  s.addNotes(`Read the table top to bottom. RL over imitation: ${paired(BC) ? f2(paired(BC)[0]) : "-"} pp. Message passing vs the same network with no edges: ${paired(MLP) ? f2(paired(MLP)[0]) : "-"} pp. ${mpNote}${genNote} Group baseline vs critic+GAE and warm start vs from scratch show what makes RL work on a laptop budget.`);
}

// 10 ------------------------------------------ generalisation + robustness
{
  const s = slide("GD Content", "Results", "Generalisation and robustness");
  image(s, "figures/generalization.png", 0.4, 1.1, 5.6, "Gap by instance group");
  const noise = data.noise || {};
  const dts = Object.keys(noise[OURS] || {}).sort();
  const hi = dts[dts.length - 1];
  const inc = (m) => (noise[m] && hi ? noise[m][hi][0] - noise[m][dts[0]][0] : NaN);
  const dt = data.downtime || {};
  const facts = [
    ["Size transfer", `trained on 10x10 only: beats the best rule on ${winsOverRule()} of ${larger().length} larger groups and the MLP on ${winsOver(MLP)} of ${larger().length}`],
    [`+-${hi ? Math.round(100 * hi) : "-"}% duration error`, `gap rises ${f1(inc(OURS))} pp (ours), ${f1(inc("FDD/MWKR"))} pp (FDD/MWKR), ${f1(inc("CP-SAT (on estimates)"))} pp (CP-SAT plan)`],
    ["Unseen downtime", `ours ${f1((dt[OURS] || [])[0])}% vs FDD/MWKR ${f1((dt["FDD/MWKR"] || [])[0])}% (gap to CP-SAT)`],
  ];
  facts.forEach(([k, v], i) => {
    const y = 1.15 + i * 1.28;
    card(s, 6.25, y, 3.25, 1.12, `fact ${i}`);
    text(s, k, { x: 6.4, y: y + 0.1, w: 3.0, h: 0.35, fontSize: 13, bold: true, color: C.accent1 });
    text(s, v, { x: 6.4, y: y + 0.45, w: 3.0, h: 0.62, fontSize: 11 });
  });
  const robustNote = inc("CP-SAT (on estimates)") > Math.max(inc(OURS), inc("FDD/MWKR"))
    ? "With noisy duration estimates, the exact CP-SAT plan degrades the most because it optimised the wrong numbers; dispatching policies degrade more gracefully."
    : "With noisy duration estimates, all methods degrade by similar amounts.";
  s.addNotes(`Left: the gap per instance group with greedy decoding, models never trained beyond 10x10. Right: robustness. ${robustNote} Downtime is never seen in training; making it an explicit feature is future work.`);
}

// 10b ------------------------- extension: job-heavy fine-tuning (only if it was run)
const JH = data.jobheavy && data.jobheavy.rows && data.jobheavy.rows.length ? data.jobheavy : null;
if (JH) {
  const s = slide("GD Content", "Results", "Scaling up: fine-tuning on job-heavy instances");
  image(s, "figures/jobheavy_slide.png", 0.4, 1.08, 4.55, "Gap before and after job-heavy fine-tuning");
  const big = JH.rows.filter((r) => r.suite !== "10x10");
  const heavy = JH.rows.filter((r) => r.ratio !== null && r.ratio >= 2.5);
  const home = JH.rows.find((r) => r.suite === "10x10");
  const wins = (k) => big.filter((r) => r[k][0] < r.rule).length;
  const minutes = JH.training ? `${Math.round(JH.training.minutes_mean)} min` : "about 30 min";
  const homeTxt = !home ? "" : home.after_minus_before[1] > 0 ? `; 10x10 cost: +${f2(home.after_minus_before[0])} pp`
    : home.after_minus_before[2] < 0 ? `; 10x10 also improves (${f2(home.after_minus_before[0])} pp)` : "; no measurable loss on 10x10";
  const ctrl = heavy.filter((r) => r.control);
  const ctrlTxt = ctrl.length ? `. Control (same 40 iterations on 10x10): job-heavy ${ctrl.map((r) => f1(r.control_minus_before[0])).join(" / ")} pp` : "";
  const facts = [
    ["Setup", `40 more PPO iterations on 20x10 ... 50x10 (2-5 jobs per machine); no new expert data; ${minutes} per run on the CPU`],
    ["Job-heavy Taillard", heavy.map((r) => `${r.suite}: ${f1(r.before[0])}% \u2192 ${f1(r.after[0])}% (rule ${f1(r.rule)}%${r.after_minus_rule[1] <= 0 && r.after_minus_rule[2] >= 0 ? ", n.s." : ""})`).join("\n")],
    ["Overall", `beats the best rule on ${wins("after")} of ${big.length} larger groups (before: ${wins("before")})${homeTxt}${ctrlTxt}`],
  ];
  facts.forEach(([k, v], i) => {
    const y = 1.1 + i * 1.3;
    card(s, 5.25, y, 4.25, 1.16, `jh fact ${i}`);
    text(s, k, { x: 5.4, y: y + 0.1, w: 4.0, h: 0.32, fontSize: 13, bold: true, color: C.accent1 });
    text(s, v, { x: 5.4, y: y + 0.44, w: 4.0, h: 0.66, fontSize: 11 });
  });
  const dev = data.device_bench;
  if (dev) {
    text(s, "Also tested: the Apple GPU (MPS) is slower than the CPU at every size.",
      { x: 5.25, y: 4.94, w: 4.25, h: 0.2, fontSize: 9, color: C.accent4 });
  }
  const improvedHeavy = heavy.filter((r) => r.after_minus_before[2] < 0).length;
  const beatsCtrl = heavy.filter((r) => r.control && r.after_minus_control[2] < 0).length;
  const ofAll = (k, n) => (k === n ? `all ${n}` : `${k} of the ${n}`);
  s.addNotes(`The 10x10 policy lost to the rules only where jobs outnumber machines by 2.5 or more, a regime it never saw. So we continued PPO, unchanged recipe, on job-heavy instances with 10 machines and 20 to 50 jobs; only the job/machine ratio changes. Fine-tuning significantly improves ${ofAll(improvedHeavy, heavy.length)} job-heavy groups${ctrl.length ? `. A control that spent the same 40 iterations on 10x10 helps a little too, by ${ctrl.map((r) => f1(-r.control_minus_before[0])).join(", ")} points, but the job-heavy fine-tune beats it on ${ofAll(beatsCtrl, ctrl.length)} groups, so most of the gain comes from the training shapes, not from longer training` : ""}. The price: square instances get slightly worse${home ? ` (10x10 ${home.after_minus_before[0] >= 0 ? "+" : ""}${f2(home.after_minus_before[0])} points)` : ""}, so mixed-shape training is the next step. The policy now beats the best rule on ${wins("after")} of ${big.length} larger groups, up from ${wins("before")}. No expert is needed at the new sizes: the group advantage only compares the policy's own samples. We also tried the Apple GPU through Metal: for this 32-wide network it is slower than the CPU at every size${dev ? ` (at most ${f2(Math.max(...dev.mps))} against at least ${f2(Math.min(...dev.cpu))} million nodes per second in a training update)` : ""}, because the work is gathers and normalisation, not big matrix products.`);
}

// 11 -------------------------------------------------------- conclusion
{
  const s = slide("GD Content", "Conclusion", "Limitations, conclusion and future work");
  const cols = [
    ["Conclusion", C.accent1, [
      `GNN-BC+PPO: ${f1(gap(OURS))}% vs ${f1(gap(bestRule()))}% for the best rule on unseen 10x10`,
      better(SCRATCH) ? `imitation warm start makes RL practical on a laptop (from scratch: ${f1(gap(SCRATCH))}%)` : "imitation warm start + group-relative PPO train in minutes",
      winsOver(MLP) > larger().length / 2 ? `the graph pays off at scale: beats the no-message-passing net on ${winsOver(MLP)} of ${larger().length} larger groups` : "every claim backed by 5 seeds, paired CIs and controlled ablations",
      ...(JH ? [`job-heavy fine-tune: ahead of the best rule on ${JH.rows.filter((r) => r.suite !== "10x10" && r.after[0] < r.rule).length} of ${JH.rows.filter((r) => r.suite !== "10x10").length} larger groups`] : [])]],
    ["Limitations", C.accent5, [
      "static JSSP training; disruptions tested, not trained",
      worse(MLP) ? `no message passing is better at 10x10 (${f1(gap(MLP))}% vs ${f1(gap(OURS))}%)` : better(MLP) ? "message passing gain over strong features is modest" : "no significant message-passing gain at 10x10",
      "random (Taillard) distribution; makespan only; shared-machine timings",
      ...(JH && JH.rows.some((r) => r.after_minus_before[1] > 0) ? [`the job-heavy policy is ${f2(Math.min(...JH.rows.filter((r) => r.after_minus_before[1] > 0).map((r) => r.after_minus_before[0])))}-${f2(Math.max(...JH.rows.filter((r) => r.after_minus_before[1] > 0).map((r) => r.after_minus_before[0])))} pp worse on square instances`] : [])]],
    ["Future work", C.accent2, [
      "self-improvement / DAgger with CP-SAT as online expert",
      "train with breakdowns and arrivals; downtime as features",
      JH ? "machine-conflict edges and attention; mixed-shape training from the start" : "machine-conflict edges and attention; larger training sizes"]],
  ];
  cols.forEach(([t, color, lines], i) => {
    const x = 0.5 + i * 3.05;
    card(s, x, 1.2, 2.85, 3.7, `col ${t}`);
    s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: 1.38, w: 0.32, h: 0.32, fill: { color }, line: { color }, objectName: `dot ${t}` });
    text(s, t, { x: x + 0.62, y: 1.36, w: 2.1, h: 0.4, fontSize: 16, bold: true, color: C.text2 });
    text(s, lines.map((l, k) => ({ text: l, options: { bullet: { indent: 12 }, breakLine: k < lines.length - 1 } })),
      { x: x + 0.2, y: 1.95, w: 2.5, h: 2.8, fontSize: 12.5, paraSpaceAfter: 8 });
  });
  s.addNotes(`Close with the honest picture: the learned policy ${better(bestRule()) ? "beats every classical rule" : "is compared against every classical rule"}, the training recipe is what makes RL work on a laptop, and ${worse(MLP) ? `an identical network without edges is better at 10x10, but the GNN generalises better (${winsOver(MLP)} of ${larger().length} larger groups)` : "the graph structure's added value over strong features is small"}. That is the question I would test next with conflict edges and larger training sizes. This is not presented as a novel architecture; the contribution is the efficient implementation, the laptop recipe and the rigorous evaluation.`);
}

// 12 -------------------------------------------------- reproducibility
{
  const s = slide("GD Content", "Conclusion", "Reproducibility and references");
  card(s, 0.5, 1.2, 5.0, 3.7, "code card", "1B2430");
  const cmds = ["pip install -r requirements.txt", "python -m pytest -q      # 29 tests", "bash scripts/run_all.sh  # all (~3 h)",
    ...(JH ? ["bash scripts/run_jobheavy.sh  # extension"] : []),
    "", "# principal experiment (~25 min)", "python scripts/train.py \\", "  --config configs/gnn_bc.yaml --seed 0",
    "python scripts/train.py \\", "  --config configs/gnn_bc_ppo.yaml --seed 0", "", "node report/build_report.js", "node report/build_slides.js"];
  text(s, cmds.join("\n"), { x: 0.7, y: 1.4, w: 4.6, h: 3.3, fontSize: 11.5, color: C.background1, fontFace: "Courier New" });
  const refs = ["Zhang et al. 2020, Learning to dispatch for JSSP via deep RL (L2D), NeurIPS",
    "Schulman et al. 2017, Proximal policy optimization algorithms, arXiv",
    "Xu et al. 2019, How powerful are graph neural networks? ICLR",
    "Kwon et al. 2020, POMO, NeurIPS; Shao et al. 2024, GRPO, arXiv",
    "Taillard 1993, Benchmarks for basic scheduling problems, EJOR",
    "Google OR-Tools CP-SAT v9.15; JSPLIB benchmark mirror"];
  text(s, "Key references (full list in the report)", { x: 5.8, y: 1.2, w: 3.7, h: 0.35, fontSize: 13, bold: true, color: C.text2 });
  text(s, refs.map((l, k) => ({ text: l, options: { bullet: { indent: 12 }, breakLine: k < refs.length - 1 } })),
    { x: 5.8, y: 1.6, w: 3.7, h: 3.3, fontSize: 11, paraSpaceAfter: 5 });
  s.addNotes("Everything is reproducible from one script; configs, seeds, logs, checkpoints and software versions are saved per run. AI assistance (Claude) was used for coding and drafting and is declared in the README and report. Invite questions.");
}

pres.writeFile({ fileName: OUT }).then(async () => {
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
});
