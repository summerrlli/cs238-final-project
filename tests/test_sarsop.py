"""Tests for sarsop_baseline.py. The SARSOP binary is not needed.
Run: python -m pytest -q tests/test_sarsop.py"""

import numpy as np
import pytest

from cs238.belief_planner import BeliefPlanner
from cs238.request_model import ACT, DELAY_PROBS, RED
from cs238.sarsop_baseline import END, NONE, FlatModel, parse_bounds
from cs238.simulator import ED, MOVE, QUERY, WAIT, Action, HospitalGraph, Position, RewardConfig

H = 20
GRAPH = HospitalGraph()
PROFILES = {"immediate": {0: 1.0}, "default": DELAY_PROBS, "fixed_3": {3: 1.0}}


def planner_action(p, t, pos, s, tau, tp):
    best, best_q = None, -np.inf
    for a in p.legal_actions(pos, tp):
        q = p.q_value(t, pos, s, tau, tp, a)
        if q > best_q + 1e-9:
            best, best_q = a, q
    return best


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("gamma", [1.0, 0.9])
def test_flat_model_reproduces_planner_value_exactly(profile, gamma):
    """The planner's policy, run exactly in the flat model, earns V0. So both are the same POMDP."""
    delays = PROFILES[profile]
    rewards = RewardConfig(reversal_cost=10, lateness_cost=1.0)
    planner = BeliefPlanner(delays, rewards, H, discount=gamma)
    v0 = planner.setup(GRAPH)
    fm = FlatModel(GRAPH, delays, rewards, H)
    # key: (flat state, last report status, its sample time, pending sample time)
    dist, value = {(fm.start, ACT, 0, None): 1.0}, 0.0
    while dist:
        nxt = {}
        for (state, s, tau, tp), w in dist.items():
            t, pos = state[0], state[1]
            a = planner_action(planner, t, pos, s, tau, tp)
            tp1 = t + 1 if a.kind == QUERY else tp
            for p, s1, r in fm.outcomes(state, a):
                value += w * p * r * gamma ** t
                if s1 == END:
                    continue
                obs = fm.observation(s1)
                key = (s1, s, tau, tp1) if obs == NONE else (s1, ("ACT", "RED", "INV").index(obs),
                                                             tp1, None)
                nxt[key] = nxt.get(key, 0.0) + w * p
        dist = nxt
    assert value == pytest.approx(v0, abs=1e-9)


def test_transition_rows_sum_to_one_and_states_are_reachable():
    fm = FlatModel(GRAPH, DELAY_PROBS, RewardConfig(), H)
    for s in fm.states:
        for a in fm.actions:
            assert sum(p for p, _, _ in fm.outcomes(s, a)) == pytest.approx(1.0)
            for _, s1, _ in fm.outcomes(s, a):
                assert s1 in fm.index


def test_belief_matches_planner_marginal():
    fm = FlatModel(GRAPH, DELAY_PROBS, RewardConfig(), H)
    pos = Position("J2")
    for tp in (None, 5):  # without and with a reply in flight (sampled at 5, now t=6)
        b = fm.belief(6, pos, RED, 3, tp, arrived_now=False)
        assert b.sum() == pytest.approx(1.0)
        z = np.zeros(3)
        for i, w in enumerate(b):
            if w:
                z[fm.states[i][2]] += w
        assert np.allclose(z, fm.m.belief(RED, 3, 6))


def test_illegal_action_costs_more_than_wait():
    fm = FlatModel(GRAPH, DELAY_PROBS, RewardConfig(), H)
    wait = sum(p * r for p, _, r in fm.outcomes(fm.start, Action(WAIT)))
    bad = sum(p * r for p, _, r in fm.outcomes(fm.start, Action(MOVE, ED)))  # not a neighbour
    assert bad == pytest.approx(wait - 1000.0)


def test_parse_bounds_reads_last_row():
    log = """ Time   |#Trial |#Backup |LBound    |UBound    |Precision  |#Alphas |#Beliefs
 0.5     10      100      12.5       30.25      17.75       4        9
 2.25    33      936      19.3711    19.3721    0.000976551 5        21
"""
    assert parse_bounds(log) == (2.25, 19.3711, 19.3721)


def test_discounted_planner_matches_sarsop_reference_values():
    """Values that SARSOP's converged bounds bracket (results/sarsop/bounds.csv)."""
    expected = {("immediate", 10): 39.3908, ("default", 10): 30.5104, ("fixed_3", 10): 16.8295}
    for (profile, cost), v in expected.items():
        p = BeliefPlanner(PROFILES[profile], RewardConfig(reversal_cost=cost), H, discount=0.9999)
        assert p.setup(GRAPH) == pytest.approx(v, abs=1e-4)


def test_neighbor_labels_describe_the_same_pomdp():
    """Neighbour-index move labels give the same states and outcomes as node labels."""
    rewards = RewardConfig(reversal_cost=10)
    by_node = FlatModel(GRAPH, DELAY_PROBS, rewards, H)
    by_nbr = FlatModel(GRAPH, DELAY_PROBS, rewards, H, move_labels="neighbors")
    assert set(by_nbr.index) == set(by_node.index)  # numbering follows the BFS order
    assert len(by_nbr.actions) == 3 + 2  # max degree 3, WAIT, QUERY
    for state in by_node.states[:-1]:
        pos = state[1]
        for a in by_nbr.actions:
            target = by_nbr.concrete(a, pos)
            ref = by_node.outcomes(state, target if target is not None else Action(MOVE, "none"))
            assert by_nbr.outcomes(state, a) == ref


def test_neighbor_labels_on_a_scaling_graph():
    from experiments.scaling.graphs import COMMIT_EDGE, generate_graph
    graph = HospitalGraph(edges=generate_graph(20, 0), commit_edge=COMMIT_EDGE)
    fm = FlatModel(graph, {0: 1.0}, RewardConfig(reversal_cost=10), H, move_labels="neighbors")
    assert len(fm.actions) == max(len(graph.neighbors(n)) for n in graph.adj) + 2
    for s in fm.states[:200]:
        for a in fm.actions:
            assert sum(p for p, _, _ in fm.outcomes(s, a)) == pytest.approx(1.0)
