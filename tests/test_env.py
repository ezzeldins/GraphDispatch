import numpy as np
import pytest

from graphdispatch.env import JobShopEnv, earliest_slot
from graphdispatch.instance import Instance, generate, generate_set, parse_standard
from graphdispatch.schedule import InfeasibleSchedule, execute, verify

FT06 = """6 6
2 1 0 3 1 6 3 7 5 3 4 6
1 8 2 5 4 10 5 10 0 10 3 4
2 5 3 4 5 8 0 9 1 1 4 7
1 5 0 5 2 5 3 3 4 8 5 9
2 9 1 3 4 5 5 4 0 3 3 1
1 3 3 3 5 9 0 10 4 4 2 1
"""


def random_rollout(env: JobShopEnv, seed: int = 0):
    rng = np.random.default_rng(seed)
    obs, rewards = env.reset(), []
    while not env.done:
        a = np.array([rng.choice(np.flatnonzero(mk)) for mk in obs.mask])
        obs, r, _ = env.step(a)
        rewards.append(r)
    return np.array(rewards)


def test_earliest_slot_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(300):
        cuts = np.sort(rng.choice(200, size=8, replace=False)).astype(float)
        starts, ends = list(cuts[0::2]), list(cuts[1::2])
        ready, p = float(rng.integers(0, 200)), float(rng.integers(1, 30))
        pos, s = earliest_slot(starts, ends, ready, p)
        brute = next(t for t in np.arange(ready, 400)
                     if all(t + p <= a or t >= b for a, b in zip(starts, ends)))
        assert s == brute
        assert pos == sum(a < s for a in starts)


@pytest.mark.parametrize("shape", [(3, 3), (6, 4), (10, 10)])
def test_random_policy_builds_feasible_schedules(shape):
    insts = generate_set(*shape, count=8, seed=1)
    env = JobShopEnv(insts)
    rewards = random_rollout(env)
    ms = env.makespan()
    for b, inst in enumerate(insts):
        assert verify(inst, env.start[b]) == pytest.approx(ms[b])
    # Return telescopes to (LB_0 - C_max) / Z.
    lb0 = np.array([i.durations.sum(axis=1).max() for i in insts])
    np.testing.assert_allclose(rewards.sum(axis=0), (lb0 - ms) / env.Z)
    assert (ms >= env.Z - 1e-9).all(), "makespan below the trivial lower bound"


def test_machine_links_follow_timeline_order():
    env = JobShopEnv(generate_set(8, 5, count=4, seed=2))
    random_rollout(env)
    for b in range(env.B):
        for seq in env.machine_sequences(b):
            for prev, nxt in zip(seq, seq[1:]):
                assert env.mach_succ[b, prev] == nxt and env.mach_pred[b, nxt] == prev
            assert env.mach_pred[b, seq[0]] == env.N and env.mach_succ[b, seq[-1]] == env.N
            starts = [env.start[b].ravel()[o] for o in seq]
            assert starts == sorted(starts)


def test_observation_shapes_and_candidates():
    env = JobShopEnv(generate_set(4, 3, count=2, seed=3))
    obs = env.reset()
    assert obs.features.shape == (2, 12, 7) and obs.neighbours.shape == (2, 12, 2)
    np.testing.assert_array_equal(obs.candidates[0], [0, 3, 6, 9])
    assert obs.features[:, :, 5].sum() == 8  # four candidates per instance
    assert (obs.neighbours == env.N).all()   # no machine arcs before any dispatch


def test_finished_job_cannot_be_selected():
    env = JobShopEnv([generate(2, 2, np.random.default_rng(0))])
    env.step(np.array([0]))
    env.step(np.array([0]))
    assert not env.mask[0, 0]
    with pytest.raises(ValueError):
        env.step(np.array([0]))


def test_downtime_is_respected():
    insts = generate_set(5, 4, count=3, seed=4)
    windows = [[(k, 20.0, 60.0) for k in range(4)] for _ in insts]
    env = JobShopEnv(insts, windows)
    random_rollout(env)
    for b, inst in enumerate(insts):
        verify(inst, env.start[b], windows[b])


def test_execute_with_planned_durations_never_delays():
    insts = generate_set(6, 6, count=4, seed=5)
    env = JobShopEnv(insts)
    random_rollout(env)
    for b, inst in enumerate(insts):
        realised = execute(inst, env.start[b])
        verify(inst, realised)
        assert (realised <= env.start[b] + 1e-9).all()


def test_parse_ft06_and_instance_validation():
    inst = parse_standard(FT06, "ft06")
    assert inst.shape == (6, 6) and inst.durations[0, 0] == 1 and inst.machines[0, 0] == 2
    with pytest.raises(ValueError):
        Instance(np.ones((2, 2), int), np.array([[0, 0], [0, 1]]))


def test_verify_rejects_infeasible():
    inst = parse_standard(FT06, name="ft06")
    env = JobShopEnv([inst])
    while not env.done:
        env.step(np.array([int(np.flatnonzero(env.mask[0])[0])]))
    good = env.start[0].copy()
    verify(inst, good)
    bad = good.copy()
    bad[0, 1] = bad[0, 0]                       # second op of job 0 starts with its predecessor
    with pytest.raises(InfeasibleSchedule, match="precedence"):
        verify(inst, bad)
    with pytest.raises(InfeasibleSchedule, match="start time"):
        verify(inst, np.full(inst.shape, np.nan))
