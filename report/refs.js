// Bibliography (alphabetical) and citation resolution: "{zhang2020,xu2019}" -> "[38, 36]".
const REFS = [
  ["adams1988", "Adams, J., Balas, E., & Zawack, D. (1988). The shifting bottleneck procedure for job shop scheduling. *Management Science*, 34(3), 391-401."],
  ["applegate1991", "Applegate, D., & Cook, W. (1991). A computational study of the job-shop scheduling problem. *ORSA Journal on Computing*, 3(2), 149-156."],
  ["balas1969", "Balas, E. (1969). Machine sequencing via disjunctive graphs: an implicit enumeration algorithm. *Operations Research*, 17(6), 941-957."],
  ["beasley1990", "Beasley, J. E. (1990). OR-Library: distributing test problems by electronic mail. *Journal of the Operational Research Society*, 41(11), 1069-1072."],
  ["bello2017", "Bello, I., Pham, H., Le, Q. V., Norouzi, M., & Bengio, S. (2017). Neural combinatorial optimization with reinforcement learning. *ICLR Workshop*. arXiv:1611.09940."],
  ["bengio2021", "Bengio, Y., Lodi, A., & Prouvost, A. (2021). Machine learning for combinatorial optimization: a methodological tour d'horizon. *European Journal of Operational Research*, 290(2), 405-421."],
  ["corsini2024", "Corsini, A., Porrello, A., Calderara, S., & Dell'Amico, M. (2024). Self-labeling the job shop scheduling problem. *Advances in Neural Information Processing Systems (NeurIPS)*, 37."],
  ["fisher1963", "Fisher, H., & Thompson, G. L. (1963). Probabilistic learning combinations of local job-shop scheduling rules. In J. F. Muth & G. L. Thompson (Eds.), *Industrial Scheduling* (pp. 225-251). Prentice-Hall."],
  ["garey1976", "Garey, M. R., Johnson, D. S., & Sethi, R. (1976). The complexity of flowshop and jobshop scheduling. *Mathematics of Operations Research*, 1(2), 117-129."],
  ["giffler1960", "Giffler, B., & Thompson, G. L. (1960). Algorithms for solving production-scheduling problems. *Operations Research*, 8(4), 487-503."],
  ["hamilton2017", "Hamilton, W. L., Ying, R., & Leskovec, J. (2017). Inductive representation learning on large graphs. *NeurIPS*, 30."],
  ["haupt1989", "Haupt, R. (1989). A survey of priority rule-based scheduling. *OR Spektrum*, 11(1), 3-16."],
  ["huang2022", "Huang, S., & Ontanon, S. (2022). A closer look at invalid action masking in policy gradient algorithms. *Proceedings of FLAIRS-35*."],
  ["ingimundardottir2018", "Ingimundardottir, H., & Runarsson, T. P. (2018). Discovering dispatching rules from data using imitation learning: a case study for the job-shop problem. *Journal of Scheduling*, 21(4), 413-428."],
  ["jsplib", "JSPLIB: job-shop scheduling benchmark instances and best-known bounds. https://github.com/tamy0612/JSPLIB (accessed 19 December 2026)."],
  ["khalil2017", "Khalil, E., Dai, H., Zhang, Y., Dilkina, B., & Song, L. (2017). Learning combinatorial optimization algorithms over graphs. *NeurIPS*, 30."],
  ["kipf2017", "Kipf, T. N., & Welling, M. (2017). Semi-supervised classification with graph convolutional networks. *ICLR*."],
  ["kool2019", "Kool, W., van Hoof, H., & Welling, M. (2019). Attention, learn to solve routing problems! *ICLR*."],
  ["kwon2020", "Kwon, Y.-D., Choo, J., Kim, B., Yoon, I., Gwon, Y., & Min, S. (2020). POMO: policy optimization with multiple optima for reinforcement learning. *NeurIPS*, 33."],
  ["lawrence1984", "Lawrence, S. (1984). *Resource constrained project scheduling: an experimental investigation of heuristic scheduling techniques (Supplement)*. GSIA, Carnegie Mellon University."],
  ["mao2019", "Mao, H., Schwarzkopf, M., Venkatakrishnan, S. B., Meng, Z., & Alizadeh, M. (2019). Learning scheduling algorithms for data processing clusters. *ACM SIGCOMM*."],
  ["park2021", "Park, J., Chun, J., Kim, S. H., Kim, Y., & Park, J. (2021). Learning to schedule job-shop problems: representation and policy learning using graph neural network and reinforcement learning. *International Journal of Production Research*, 59(11), 3360-3377."],
  ["paszke2019", "Paszke, A., et al. (2019). PyTorch: an imperative style, high-performance deep learning library. *NeurIPS*, 32."],
  ["perron", "Perron, L., & Didier, F. CP-SAT solver, Google OR-Tools v9.15 (software). https://developers.google.com/optimization."],
  ["ross2011", "Ross, S., Gordon, G., & Bagnell, D. (2011). A reduction of imitation learning and structured prediction to no-regret online learning. *AISTATS*."],
  ["roy1964", "Roy, B., & Sussmann, B. (1964). Les problemes d'ordonnancement avec contraintes disjonctives. Note DS no. 9 bis, SEMA, Paris."],
  ["schlichtkrull2018", "Schlichtkrull, M., Kipf, T. N., Bloem, P., van den Berg, R., Titov, I., & Welling, M. (2018). Modeling relational data with graph convolutional networks. *ESWC*."],
  ["schulman2016", "Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2016). High-dimensional continuous control using generalized advantage estimation. *ICLR*."],
  ["schulman2017", "Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. arXiv:1707.06347."],
  ["sels2012", "Sels, V., Gheysen, N., & Vanhoucke, M. (2012). A comparison of priority rules for the job shop scheduling problem solved by simulation. *International Journal of Production Research*, 50(15), 4255-4270."],
  ["shao2024", "Shao, Z., et al. (2024). DeepSeekMath: pushing the limits of mathematical reasoning in open language models. arXiv:2402.03300."],
  ["silver2016", "Silver, D., et al. (2016). Mastering the game of Go with deep neural networks and tree search. *Nature*, 529, 484-489."],
  ["song2023", "Song, W., Chen, X., Li, Q., & Cao, Z. (2023). Flexible job-shop scheduling via graph neural network and deep reinforcement learning. *IEEE Transactions on Industrial Informatics*, 19(2), 1600-1610."],
  ["storer1992", "Storer, R. H., Wu, S. D., & Vaccari, R. (1992). New search spaces for sequencing problems with application to job shop scheduling. *Management Science*, 38(10), 1495-1509."],
  ["taillard1993", "Taillard, E. (1993). Benchmarks for basic scheduling problems. *European Journal of Operational Research*, 64(2), 278-285."],
  ["velickovic2018", "Velickovic, P., Cucurull, G., Casanova, A., Romero, A., Lio, P., & Bengio, Y. (2018). Graph attention networks. *ICLR*."],
  ["vinyals2015", "Vinyals, O., Fortunato, M., & Jaitly, N. (2015). Pointer networks. *NeurIPS*, 28."],
  ["xu2019", "Xu, K., Hu, W., Leskovec, J., & Jegelka, S. (2019). How powerful are graph neural networks? *ICLR*."],
  ["yamada1992", "Yamada, T., & Nakano, R. (1992). A genetic algorithm applicable to large-scale job-shop problems. *Parallel Problem Solving from Nature (PPSN II)*, 281-290."],
  ["zhang2020", "Zhang, C., Song, W., Cao, Z., Zhang, J., Tan, P. S., & Xu, C. (2020). Learning to dispatch for job shop scheduling via deep reinforcement learning. *NeurIPS*, 33."],
];
const INDEX = Object.fromEntries(REFS.map(([k], i) => [k, i + 1]));

function cite(text) {
  return text.replace(/\{([a-z0-9_,]+)\}/g, (whole, keys) => {
    const ks = keys.split(",");
    if (!ks.every((k) => k in INDEX)) return whole;
    return `[${ks.map((k) => INDEX[k]).join(", ")}]`;
  });
}

const bibliography = () => REFS.map(([, t], i) => `[${i + 1}] ${t}`);
module.exports = { cite, bibliography, INDEX };
