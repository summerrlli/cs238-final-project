"""Tests for pomdp_baselines.py. Run: python -m pytest -q"""

import numpy as np
import pytest

from cs238.belief_planner import BeliefPlanner
from cs238.pomdp_baselines import QMDPPolicy
from cs238.request_model import ACT, DELAY_PROBS, INV, RED
from cs238.simulator import (ED, J2, J4, MOVE, QUERY, Action, HospitalGraph, Position, RewardConfig,
                             make_scenario, run_episode)

GRAPH = HospitalGraph()
DELAYS = ({0: 1.0}, DELAY_PROBS, {3: 1.0})


def qmdp(delay_probs=DELAY_PROBS, cost=10, horizon=20):
    p = QMDPPolicy(delay_probs, RewardConfig(reversal_cost=cost), horizon)
    p.setup(GRAPH)
    return p


def planner(delay_probs=DELAY_PROBS, cost=10, horizon=20):
    p = BeliefPlanner(delay_probs, RewardConfig(reversal_cost=cost), horizon)
    p.setup(GRAPH)
    return p


@pytest.mark.parametrize("delay_probs", DELAYS)
def test_qmdp_is_upper_bound_on_exact_value(delay_probs):
    """QMDP sees the state from the next step on, so V_QMDP(t, pos, z) >= V_exact(t, pos, z, t)."""
    q, p = qmdp(delay_probs), planner(delay_probs)
    for t in (0, 3, 8, 15, 19):
        for pos in (Position("J1"), Position(J2), Position("J3", J4, 2), Position(J4)):
            for z in (ACT, RED, INV):
                assert q.value(t, pos, z) >= p.value(t, pos, z, t, None) - 1e-9


def test_qmdp_equals_exact_value_on_last_step():
    """At t = H-1 no later information can matter, so the two coincide."""
    q, p = qmdp(), planner()
    for pos in (Position(J4), Position(J2), Position("J3", J4, 1)):
        for z in (ACT, RED, INV):
            assert np.isclose(q.value(19, pos, z), p.value(19, pos, z, 19, None))


def test_qmdp_hand_value_one_step_from_ed():
    """At J4 with z=ACT known, moving to ED is worth -1 + T[ACT] @ payoff(ED)."""
    q = qmdp()
    expected = -1 + 0.85 * 100 + 0.10 * -50 + 0.05 * -20
    assert np.isclose(q.q_mdp(10, Position(J4), ACT, Action(MOVE, ED)), expected)


@pytest.mark.parametrize("delay_probs", DELAYS)
def test_qmdp_never_queries_and_respects_guard(delay_probs):
    for seed in range(20):
        r = run_episode(qmdp(delay_probs), make_scenario(seed, 20, delay_probs=delay_probs),
                        GRAPH, RewardConfig(reversal_cost=10))
        assert r.query_count == 0  # QMDP never sees value in information
        assert all(row["action"] != QUERY for row in r.trace)


# ---- voi_myopic ----
from cs238.pomdp_baselines import VOIMyopicPolicy  # noqa: E402


def voi(delay_probs=DELAY_PROBS, cost=10, query_cost=2.0, horizon=20):
    p = VOIMyopicPolicy(delay_probs, RewardConfig(reversal_cost=cost, query_cost=query_cost), horizon)
    p.setup(GRAPH)
    return p


@pytest.mark.parametrize("delay_probs", DELAYS)
def test_voi_respects_pending_guard_and_runs(delay_probs):
    # The simulator raises if a policy queries while a reply is pending.
    for seed in range(20):
        run_episode(voi(delay_probs), make_scenario(seed, 20, delay_probs=delay_probs),
                    GRAPH, RewardConfig(reversal_cost=10))


def test_voi_zero_delay_reply_used_next_step():
    p = voi({0: 1.0})
    r = run_episode(p, make_scenario(3, 20, delay_probs={0: 1.0}), GRAPH, p.w.R)
    queries = [row for row in r.trace if row["action"] == QUERY]
    assert queries, "test is vacuous unless the policy queries"
    for row in queries:  # with D = 0 the reply is in the same step's result
        assert row["report"] is not None and not row["pending"]


def test_voi_never_queries_when_query_is_very_expensive():
    p = voi(query_cost=1e6)
    for seed in range(20):
        assert run_episode(p, make_scenario(seed, 20), GRAPH, p.w.R).query_count == 0


def test_no_query_value_is_below_exact_value():
    """W restricts the action set, so it can never beat the exact planner."""
    p, w = planner(), voi().w
    for t in (0, 4, 10, 19):
        for pos in (Position("SUPPLY"), Position(J2), Position(J4)):
            for s in (ACT, RED):
                assert w.value(t, pos, s, t, None) <= p.value(t, pos, s, t, None) + 1e-9


def test_voi_gain_matches_definition():
    p = voi()
    gain = p.query_gain(2, Position(J2), ACT, 0)
    direct = p.w.q_value(2, Position(J2), ACT, 0, None, Action(QUERY)) - max(
        p.w.q_value(2, Position(J2), ACT, 0, None, a) for a in p.w.legal_actions(Position(J2), None))
    assert np.isclose(gain, direct)


def test_no_query_value_matches_simulation():
    """W(0) is the expected reward of acting greedily on W without querying."""
    rewards = RewardConfig(reversal_cost=10, query_cost=1e6)
    policy = VOIMyopicPolicy(DELAY_PROBS, rewards, 20)
    graph = HospitalGraph()
    w0 = policy.setup(graph)
    results = [run_episode(policy, make_scenario(s, 20), graph, rewards) for s in range(1000, 1500)]
    x = np.array([r.total_reward for r in results])
    assert sum(r.query_count for r in results) == 0
    assert abs(x.mean() - w0) < 3 * x.std(ddof=1) / np.sqrt(len(x))
