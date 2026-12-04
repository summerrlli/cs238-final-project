"""Tests for despot.py. Run: python -m pytest -q tests/test_despot.py"""

from collections import Counter

import numpy as np
import pytest

from cs238.belief_planner import BeliefPlanner
from cs238.despot import DESPOTPolicy, _VNode
from cs238.request_model import ACT, DELAY_PROBS, RED
from cs238.simulator import (ED, J1, J2, J3, J4, MOVE, QUERY, SUPPLY, WAIT, Action, HospitalGraph,
                             Position, RewardConfig, make_scenario, run_episode)

H = 20
GRAPH = HospitalGraph()


def make(rewards=None, **kw):
    p = DESPOTPolicy(DELAY_PROBS, rewards or RewardConfig(), H, **kw)
    p.setup(GRAPH)
    return p


def prepare(p, t, s, tau, tp):
    """Sample scenarios at a root the way search() does, without searching."""
    p.U = p.rng.random((p.K, H + 1, 2))
    z, pj, pt = p.sample_root(t, s, tau, tp, p.K)
    p.Z = p._trajectories(t, z)
    p._ub_cache, p._lb_cache = {}, {}
    return z, pj, pt


def test_root_sample_matches_exact_belief_without_pending():
    p = make(seed=1)
    z, _, pt = p.sample_root(9, RED, 4, None, 20000)
    assert np.allclose(np.bincount(z, minlength=3) / 20000, p.m.belief(RED, 4, 9), atol=0.015)
    assert (pt == -1).all()


def test_root_sample_with_pending_reply():
    p = make(seed=2)
    t, s, tau, tp = 8, ACT, 2, 7  # reply sampled at 7, still pending at 8
    z, j, arrive = p.sample_root(t, s, tau, tp, 20000)
    assert np.allclose(np.bincount(z, minlength=3) / 20000, p.m.belief(s, tau, t), atol=0.015)
    assert np.allclose(np.bincount(j, minlength=3) / 20000, p.m.belief(s, tau, tp), atol=0.015)
    # D >= t - tp + 1 = 2, so arrival is at tp + 2 or tp + 3, in ratio 0.2 : 0.1.
    counts = Counter(arrive.tolist())
    assert set(counts) == {tp + 2, tp + 3}
    assert counts[tp + 2] / 20000 == pytest.approx(2 / 3, abs=0.015)


def test_scenario_model_matches_simulator():
    """A fixed script with a query earns the same mean reward here as in the simulator."""
    rewards = RewardConfig(reversal_cost=10, lateness_cost=2.0)
    script = [Action(MOVE, J1), Action(MOVE, J2), Action(QUERY), Action(MOVE, J3),
              Action(MOVE, J4), Action(WAIT), Action(MOVE, J4), Action(MOVE, J4), Action(MOVE, ED)]
    p = make(rewards, K=5000, seed=3)
    z, pj, pt = prepare(p, 0, ACT, 0, None)
    k, pos, total, t = np.arange(p.K), Position(SUPPLY), np.zeros(p.K), 0
    for a in script:
        pos, z, pj, pt, _, r, done = p._step(t, pos, k, z, pj, pt, a)
        total, t = total + r, t + 1
        if done:
            break

    class Script:
        name = "script"

        def reset(self):
            self.i = 0

        def act(self, obs, graph):
            self.i += 1
            return script[self.i - 1]

    sim = [run_episode(Script(), make_scenario(s, H), GRAPH, rewards).total_reward
           for s in range(5000)]
    se = np.sqrt(np.var(total) / len(total) + np.var(sim) / len(sim))
    assert abs(np.mean(total) - np.mean(sim)) < 4 * se


def test_query_observations_follow_the_delay_distribution():
    p = make(K=20000, seed=6)
    z, pj, pt = prepare(p, 3, ACT, 3, None)
    k = np.arange(p.K)
    _, z1, pj1, pt1, obs, _, _ = p._step(3, Position(J2), k, z, pj, pt, Action(QUERY))
    # A reply arrives at once with probability 0.4 and then reports z_4.
    assert np.mean(obs != -1) == pytest.approx(DELAY_PROBS[0], abs=0.015)
    assert (obs[obs != -1] == z1[obs != -1]).all()
    assert (pt1[obs != -1] == -1).all() and (pj1 == z1).all()


def test_hindsight_bound_is_an_upper_bound():
    """Hindsight beats the default policy per scenario and the exact value on average."""
    rewards = RewardConfig(reversal_cost=10, lateness_cost=1.0)
    exact = BeliefPlanner(DELAY_PROBS, rewards, H).setup(GRAPH)
    p = make(rewards, K=4000, seed=7)
    prepare(p, 0, ACT, 0, None)
    k = np.arange(p.K)
    node = _VNode(0, Position(SUPPLY), None, k, p.Z[:, 0], np.zeros(p.K, dtype=np.int64),
                  np.full(p.K, -1, dtype=np.int64), 1.0, None)
    _, lb = p._rollout(0, node.pos, k, node.z, node.pj, node.pt)
    p._upper_value(node)
    ub = p._ub_cache[(0, node.pos)][p.suffix_id[k, 0]]
    assert (ub >= lb - 1e-9).all()
    assert ub.mean() >= exact


def test_bounds_bracket_and_closed_search_matches_planner_near_the_end():
    """Two steps from the deadline the bounds meet. The action matches the planner, up to noise."""
    rewards = RewardConfig(reversal_cost=10)
    planner = BeliefPlanner(DELAY_PROBS, rewards, H)
    planner.setup(GRAPH)
    p = make(rewards, K=2000, max_trials=10000, seed=5)
    for pos in (Position(J4), Position(J3, J4, 2), Position(J2)):
        root = p.search(18, pos, ACT, 15, None)
        assert root.upper - root.lower <= 1e-6
        acts = planner.legal_actions(pos, None)
        best = max(root.children.values(), key=lambda x: x.lower).action
        q = {a: planner.q_value(18, pos, ACT, 15, None, a) for a in acts}
        assert q[best] == pytest.approx(max(q.values()), abs=1.0)


def test_lower_bound_never_exceeds_upper_bound_during_search():
    p = make(RewardConfig(reversal_cost=10), K=300, max_trials=200, lam=0.1, seed=8)
    for t, pos, s, tau, tp in [(0, Position(SUPPLY), ACT, 0, None), (6, Position(J2), ACT, 3, 5)]:
        root = p.search(t, pos, s, tau, tp)
        stack = [root]
        while stack:
            v = stack.pop()
            assert v.lower <= v.upper + 1e-9
            assert v.lower >= v.default_value - 1e-9
            for q in (v.children or {}).values():
                assert q.lower <= q.upper + 1e-9
                stack.extend(q.children.values())


def test_heavy_regularisation_falls_back_to_the_default_policy():
    p = make(RewardConfig(reversal_cost=10), K=200, max_trials=200, lam=1000.0, seed=9)
    root = p.search(0, Position(SUPPLY), ACT, 0, None)
    assert root.lower == pytest.approx(root.default_value)
    q = max(root.children.values(), key=lambda x: x.lower) if root.children else None
    assert q is None or root.default_value >= q.lower


@pytest.mark.parametrize("default", ["to_ed", "mode_mdp"])
def test_never_queries_while_pending(default):
    p = make(K=100, max_trials=30, default=default, seed=4)
    rewards = RewardConfig()
    for seed in range(5):
        run_episode(p, make_scenario(seed, H), GRAPH, rewards)  # the simulator raises if illegal


def test_rejects_unknown_default():
    with pytest.raises(ValueError):
        DESPOTPolicy(DELAY_PROBS, default="nope")
