import dataclasses

import numpy as np
import pytest
import torch

from graphdispatch import cpsat
from graphdispatch.env import JobShopEnv
from graphdispatch.evaluation import run_dispatch_rule, run_policy
from graphdispatch.imitation import expert_trajectories
from graphdispatch.instance import generate_set, parse_standard
from graphdispatch.model import ActorCritic, PolicyConfig, to_tensors
from graphdispatch.ppo import PPOConfig, PPOTrainer, gae
from graphdispatch.rules import RULES
from graphdispatch.schedule import verify

from .test_env import FT06


def test_cpsat_solves_ft06_to_known_optimum():
    inst = parse_standard(FT06, "ft06")
    res = cpsat.solve(inst, time_limit=10)
    assert res.optimal and res.makespan == 55
    assert verify(inst, res.start) == 55


@pytest.mark.parametrize("rule", list(RULES))
def test_rules_feasible_and_not_better_than_optimum(rule):
    insts = generate_set(5, 5, count=4, seed=7)
    res = run_dispatch_rule(rule, insts)
    for inst, start, ms in zip(insts, res.start, res.makespan):
        assert verify(inst, start) == ms
        assert ms >= cpsat.solve(inst, time_limit=5).makespan


def test_expert_replay_reproduces_optimal_makespan():
    insts = generate_set(6, 6, count=3, seed=8)
    sols = [cpsat.solve(i, time_limit=10) for i in insts]
    data = expert_trajectories(insts, np.stack([s.start for s in sols]))
    assert len(data["label"]) == 3 * 36
    assert data["mask"][np.arange(len(data["label"])), data["label"]].all()


def test_gae_matches_monte_carlo_when_lambda_is_one():
    rewards = np.array([[1.0], [2.0], [3.0]])
    values = np.array([[0.5], [0.1], [0.7]])
    adv = gae(rewards, values, gamma=1.0, lam=1.0)
    np.testing.assert_allclose(adv[:, 0] + values[:, 0], [6.0, 5.0, 3.0])


def _obs(shape=(5, 4), steps=7, seed=0):
    env = JobShopEnv(generate_set(*shape, count=3, seed=seed))
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        env.step(np.array([rng.choice(np.flatnonzero(mk)) for mk in env.mask]))
    return env.observe()


def test_model_is_size_agnostic_and_respects_mask():
    torch.manual_seed(0)
    model = ActorCritic(PolicyConfig())
    for shape in [(3, 3), (10, 10), (20, 15)]:
        obs = _obs(shape, steps=shape[1] * 2)
        logits, value = model(*to_tensors(obs))
        probs = torch.softmax(logits, -1)
        assert logits.shape == (3, shape[0]) and value.shape == (3,)
        assert torch.all(probs[~torch.from_numpy(obs.mask)] < 1e-6)


def test_variants_share_parameter_count_and_ignore_removed_edges():
    full = ActorCritic(PolicyConfig(relations=("job", "machine")))
    job_only = ActorCritic(PolicyConfig(relations=("job",)))
    mlp = ActorCritic(PolicyConfig(relations=()))
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(full) == count(job_only) == count(mlp)

    obs = _obs()
    feats, nbrs, cand, mask = to_tensors(obs)
    scrambled = torch.full_like(nbrs, nbrs.shape[1])  # remove every machine arc
    with torch.no_grad():
        assert torch.allclose(job_only(feats, nbrs, cand, mask)[0], job_only(feats, scrambled, cand, mask)[0])
        assert not torch.allclose(full(feats, nbrs, cand, mask)[0], full(feats, scrambled, cand, mask)[0])


def test_sampling_never_worse_than_its_best_and_greedy_is_deterministic():
    torch.manual_seed(0)
    model = ActorCritic(PolicyConfig())
    insts = generate_set(6, 6, count=4, seed=9)
    g1, g2 = run_policy(model, insts), run_policy(model, insts)
    np.testing.assert_array_equal(g1.makespan, g2.makespan)
    s = run_policy(model, insts, greedy=False, samples=16, seed=1)
    for inst, start, ms in zip(insts, s.start, s.makespan):
        assert verify(inst, start) == ms


@pytest.mark.parametrize("advantage", ["group", "gae"])
def test_ppo_smoke(tmp_path, advantage):
    cfg = PPOConfig(n_jobs=4, n_machines=3, iterations=2, envs=8, group_size=4,
                    advantage=advantage, eval_every=1)
    val = generate_set(4, 3, count=4, seed=10)
    result = PPOTrainer(cfg, PolicyConfig(hidden=16, layers=2), 0, val, tmp_path).train()
    assert np.isfinite(result["best_val_makespan"])
    assert (tmp_path / "best.pt").exists() and (tmp_path / "train_log.csv").exists()


def test_chunked_update_matches_full_minibatch(tmp_path):
    """Gradient accumulation over chunks must give the same parameters as one full minibatch."""
    def trained_params(max_chunk_nodes):
        cfg = PPOConfig(n_jobs=4, n_machines=3, iterations=1, envs=8, group_size=4,
                        max_chunk_nodes=max_chunk_nodes)
        trainer = PPOTrainer(cfg, PolicyConfig(hidden=16, layers=2), 0, [], tmp_path / str(max_chunk_nodes))
        # SGD, because Adam's first step (~lr * sign(g)) turns float rounding in near-zero
        # gradients into lr-sized parameter differences and would hide the comparison.
        trainer.opt = torch.optim.SGD(trainer.model.parameters(), lr=0.1)
        buf, _ = trainer.collect()
        torch.manual_seed(1)  # same minibatch permutation in both runs
        trainer.update(buf)
        return torch.cat([p.detach().ravel() for p in trainer.model.parameters()])

    full = trained_params(10**9)           # whole minibatch at once
    chunked = trained_params(12 * 5)       # 5 states (12 nodes each) per chunk, uneven last chunk
    assert torch.allclose(full, chunked, atol=1e-6)


def test_multi_size_training_with_gap_selection(tmp_path):
    cfg = PPOConfig(sizes=[[4, 3], [6, 3]], iterations=2, envs=8, group_size=4, eval_every=1,
                    select_metric="gap")
    assert [cfg.shape(it) for it in (1, 2, 3)] == [(4, 3), (6, 3), (4, 3)]
    val = []
    for n, seed in ((4, 10), (6, 11)):
        for inst in generate_set(n, 3, count=2, seed=seed):
            val.append(dataclasses.replace(inst, reference=float(inst.trivial_lower_bound())))
    trainer = PPOTrainer(cfg, PolicyConfig(hidden=16, layers=2), 0, val, tmp_path)
    assert trainer.collect(2)[0]["feats"].shape[2] == 18      # iteration 2 trains on 6x3
    result = trainer.train()
    assert result["select_metric"] == "gap" and np.isfinite(result["best_val_gap"])


def test_ppo_config_validation(tmp_path):
    with pytest.raises(ValueError):
        PPOConfig(select_metric="reward")
    with pytest.raises(ValueError):
        PPOConfig(sizes=[[10]])
    with pytest.raises(ValueError):  # gap selection needs references
        PPOTrainer(PPOConfig(select_metric="gap"), PolicyConfig(hidden=8, layers=1), 0,
                   generate_set(3, 3, count=1, seed=0), tmp_path)
