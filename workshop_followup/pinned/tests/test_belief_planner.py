"""Tests for belief_planner.py. Run: python -m pytest -q"""

import itertools

import numpy as np
import pytest

import request_model as rm
from belief_planner import BeliefPlanner
from request_model import ACT, DELAY_PROBS, T_Z
from simulator import (ED, J3, J4, MOVE, QUERY, SUPPLY, Action, HospitalGraph, Position,
                       RewardConfig, Scenario, make_scenario, run_episode)

GRAPH = HospitalGraph()


def planner(delay_probs=DELAY_PROBS, cost=10, horizon=20):
    p = BeliefPlanner(delay_probs, RewardConfig(reversal_cost=cost), horizon)
    p.setup(GRAPH)
    return p


class Recorder:
    """Wraps the planner and records each observation and action."""

    def __init__(self, p):
        self.p, self.name, self.log = p, p.name, []

    def reset(self):
        self.p.reset()

    def act(self, obs, graph):
        a = self.p.act(obs, graph)
        self.log.append((obs, a))
        return a


def test_immediate_reply_arrives_next_step():
    p = planner({0: 1.0})
    assert p.arrival_prob(tp=5, t_next=5) == 1.0  # fresh query, D = 0
    rec = Recorder(p)
    run_episode(rec, make_scenario(3, 20, delay_probs={0: 1.0}), GRAPH,
                RewardConfig(reversal_cost=10))
    for (obs, a), (nxt, _) in zip(rec.log, rec.log[1:]):
        if a.kind == QUERY:  # reply is already in the next observation
            assert not nxt.query_pending and nxt.last_report.sample_time == obs.t + 1


def test_arrival_probability_is_conditional_on_not_arrived():
    p = planner({0: 0.4, 1: 0.3, 2: 0.2, 3: 0.1})
    assert np.isclose(p.arrival_prob(4, 4), 0.4)        # age -1: P(D=0)
    assert np.isclose(p.arrival_prob(4, 5), 0.3 / 0.6)  # P(D=1 | D>0)
    assert np.isclose(p.arrival_prob(4, 7), 1.0)        # P(D=3 | D>2)


def test_pending_query_guard():
    p = planner()
    assert all(a.kind != QUERY for a in p.legal_actions(Position(J3), pending=4))
    # The simulator raises if a policy queries while one is pending, so full
    # episodes finishing is itself the check.
    for seed in range(20):
        for dp in ({3: 1.0}, DELAY_PROBS):
            run_episode(planner(dp), make_scenario(seed, 20, delay_probs=dp), GRAPH,
                        RewardConfig(reversal_cost=10))


def test_reversal_charged_once():
    p = planner(cost=10)
    _, rev = p.advance(Position(J3, J4, 2), J3)  # turn around mid-segment
    assert rev
    pos, _ = p.advance(Position(J3, J4, 2), J3)
    _, rev_again = p.advance(pos, J3)  # keep going backward
    assert not rev_again
    _, rev_forward = p.advance(Position(J3), J4)  # forward entry is free
    assert not rev_forward
    # Bellman check: turning around costs move + reversal once, then V(next).
    nxt, _ = p.advance(Position(J3, J4, 2), J3)
    q = p.q_value(5, Position(J3, J4, 2), ACT, 0, None, rm_action(J3))
    assert np.isclose(q, -1 - 10 + p.value(6, nxt, ACT, 0, None))
    q2 = p.q_value(6, nxt, ACT, 0, None, rm_action(J3))  # continuing: no charge
    nxt2, _ = p.advance(nxt, J3)
    assert np.isclose(q2, -1 + p.value(7, nxt2, ACT, 0, None))


def rm_action(target):
    from simulator import Action
    return Action(MOVE, target)


def test_arrival_beats_timeout_at_horizon():
    p = planner(horizon=20)
    q = p.q_value(19, Position(J4), ACT, 19, None, rm_action(ED))  # arrive at t=20
    # Scored with the belief at arrival (one step after a certain ACT report),
    # not as a timeout (-40): 0.85*100 + 0.10*(-50) + 0.05*(-20) - 1 = 78.
    assert np.isclose(q, -1 + 0.85 * 100 + 0.10 * -50 + 0.05 * -20)
    assert not np.isclose(q, -1 + p.R.timeout)


def test_planner_belief_matches_simulator_belief():
    p = planner()
    rec = Recorder(p)
    run_episode(rec, make_scenario(11, 20), GRAPH, RewardConfig(reversal_cost=10))
    for obs, _ in rec.log:
        r = obs.last_report
        assert np.allclose(p.belief(r.status, r.sample_time, obs.t), obs.belief)


def exact_expected_reward(p, horizon, delay_probs, max_queries):
    """Brute force: average the planner's reward over every request path and
    every delay sequence, weighted by probability."""
    total = 0.0
    for tail in itertools.product(range(3), repeat=horizon):
        z = (ACT,) + tail
        pz = np.prod([T_Z[a, b] for a, b in zip(z, z[1:])])
        if pz == 0:
            continue
        for ds in itertools.product(delay_probs, repeat=max_queries):
            pd = np.prod([delay_probs[d] for d in ds])
            delays = ds + (0,) * (horizon - max_queries)  # never used, checked below
            r = run_episode(p, Scenario(z, delays), GRAPH, p.R)
            assert r.query_count <= max_queries
            total += pz * pd * r.total_reward
    return total


@pytest.mark.parametrize("delay_probs", [{0: 1.0}, {0: 0.5, 2: 0.5}])
def test_value_equals_brute_force_expectation(delay_probs):
    """V(start) must equal the planner's true expected reward, found by
    enumerating all outcomes on a short horizon (8 is just enough to reach ED)."""
    p = planner(delay_probs, horizon=8)
    v0 = p.value(0, Position("SUPPLY"), ACT, 0, None)
    assert np.isclose(v0, exact_expected_reward(p, 8, delay_probs, max_queries=4))


def test_value_matches_monte_carlo_full_horizon():
    p = planner()
    v0 = p.value(0, Position("SUPPLY"), ACT, 0, None)
    rewards = [run_episode(p, make_scenario(s, 20), GRAPH, p.R).total_reward
               for s in range(2000)]
    assert abs(np.mean(rewards) - v0) < 4 * np.std(rewards) / np.sqrt(len(rewards))


def test_planner_does_not_read_true_status():
    """Same observations -> same action, whatever the hidden future holds."""
    p = planner()
    a = run_episode(p, Scenario((ACT,) * 21, (1,) * 20), GRAPH, p.R)
    b = run_episode(p, Scenario((ACT,) + (rm.INV,) * 20, (1,) * 20), GRAPH, p.R)
    assert a.trace[0]["action"] == b.trace[0]["action"]


@pytest.mark.parametrize("delay_probs", [{0: 1.0}, DELAY_PROBS, {3: 1.0}])
def test_state_count_within_bound(delay_probs):
    from belief_planner import num_positions, state_bound
    assert num_positions(GRAPH) == 19  # 7 nodes + 2*(2 + 1 + 3) interior points
    p = planner(delay_probs)
    assert 0 < p.cache_size() <= state_bound(GRAPH, 20, delay_probs)


def test_immediate_replies_never_query_at_supply():
    """With D=0 a reply can wait until the branch at J2, so querying at SUPPLY
    is never strictly optimal, whatever the time or report age."""
    p = BeliefPlanner({0: 1.0}, RewardConfig(reversal_cost=10), 20)
    p.setup(HospitalGraph())
    pos = Position(SUPPLY)
    for t in range(20):
        for tau in range(t + 1):
            q = {a: p.q_value(t, pos, ACT, tau, None, a) for a in p.legal_actions(pos, None)}
            best_other = max(v for a, v in q.items() if a.kind != QUERY)
            assert q[Action(QUERY)] <= best_other + 1e-9
