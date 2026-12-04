"""Tests for pomcp.py. Run: python -m pytest -q tests/test_pomcp.py"""

from collections import Counter

import numpy as np
import pytest

from cs238.belief_planner import BeliefPlanner
from cs238.pomcp import POMCPPolicy
from cs238.request_model import ACT, DELAY_PROBS, RED
from cs238.simulator import (ED, J1, J2, J3, J4, MOVE, QUERY, WAIT, Action, HospitalGraph, Position,
                             RewardConfig, make_scenario, run_episode)

H = 20
GRAPH = HospitalGraph()


def make(rewards=None, **kw):
    p = POMCPPolicy(DELAY_PROBS, rewards or RewardConfig(), H, **kw)
    p.setup(GRAPH)
    return p


def test_root_sample_matches_exact_belief_without_pending():
    p = make(seed=1)
    counts = Counter(p.sample_root(9, RED, 4, None)[0] for _ in range(20000))
    freq = np.array([counts[z] for z in range(3)]) / 20000
    assert np.allclose(freq, p.m.belief(RED, 4, 9), atol=0.015)


def test_root_sample_with_pending_reply():
    """Sampled z_t matches the exact belief while the reply is still pending."""
    p = make(seed=2)
    t, s, tau, tp = 8, ACT, 2, 7  # reply sampled at 7, still pending at 8
    samples = [p.sample_root(t, s, tau, tp) for _ in range(20000)]
    freq = np.array([sum(z == k for z, _ in samples) for k in range(3)]) / 20000
    assert np.allclose(freq, p.m.belief(s, tau, t), atol=0.015)
    j_freq = np.array([sum(pend[0] == k for _, pend in samples) for k in range(3)]) / 20000
    assert np.allclose(j_freq, p.m.belief(s, tau, tp), atol=0.015)
    # D >= t - tp + 1 = 2, so arrival is at tp + 2 or tp + 3, in ratio 0.2 : 0.1.
    arrivals = Counter(pend[1] for _, pend in samples)
    assert set(arrivals) == {tp + 2, tp + 3}
    assert arrivals[tp + 2] / 20000 == pytest.approx(2 / 3, abs=0.015)


def test_generative_model_matches_simulator():
    """A fixed script with a query earns the same mean reward in the model and the simulator."""
    rewards = RewardConfig(reversal_cost=10, lateness_cost=2.0)
    script = [Action(MOVE, J1), Action(MOVE, J2), Action(QUERY), Action(MOVE, J3),
              Action(MOVE, J4), Action(WAIT), Action(MOVE, J4), Action(MOVE, J4), Action(MOVE, ED)]
    p = make(rewards, seed=3)
    model = []
    for _ in range(5000):
        t, pos, z, pend, total = 0, Position("SUPPLY"), ACT, None, 0.0
        for a in script:
            pos, z, pend, _, r, done = p.step(t, pos, z, pend, a)
            total, t = total + r, t + 1
            if done:
                break
        model.append(total)

    class Script:
        name = "script"

        def reset(self):
            self.i = 0

        def act(self, obs, graph):
            self.i += 1
            return script[self.i - 1]

    sim = [run_episode(Script(), make_scenario(s, H), GRAPH, rewards).total_reward
           for s in range(5000)]
    se = np.sqrt(np.var(model) / len(model) + np.var(sim) / len(sim))
    assert abs(np.mean(model) - np.mean(sim)) < 4 * se


def test_never_queries_while_pending():
    p = make(n_sims=200, seed=4)
    rewards = RewardConfig()
    for seed in range(10):
        run_episode(p, make_scenario(seed, H), GRAPH, rewards)  # the simulator raises if illegal


def test_rollout_heads_to_ed():
    p = make()
    assert [p._next_hop(Position(n)) for n in ("SUPPLY", J1, J2, J3, J4)] == [J1, J2, J3, J4, ED]
    assert p._next_hop(Position(J2, "ALT", 1)) == J2


def test_large_budget_matches_planner_near_the_end():
    """Two steps from the deadline the tree sees every outcome, so POMCP matches the planner."""
    rewards = RewardConfig(reversal_cost=10)
    planner = BeliefPlanner(DELAY_PROBS, rewards, H)
    planner.setup(GRAPH)
    p = make(rewards, n_sims=3000, seed=5)
    for pos in (Position(J4), Position(J3, J4, 2), Position(J2)):
        root = p.search(18, pos, ACT, 15, None)
        acts = p.legal(pos, None)
        best_pomcp = max(acts, key=lambda a: root.children[a].value)
        q = {a: planner.q_value(18, pos, ACT, 15, None, a) for a in acts}
        assert q[best_pomcp] == pytest.approx(max(q.values()), abs=1.0)


def test_rejects_unknown_rollout():
    with pytest.raises(ValueError):
        POMCPPolicy(DELAY_PROBS, rollout="nope")
