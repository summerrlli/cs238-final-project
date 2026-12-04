"""Tests for the scaling-study graph generator. Run: python -m pytest -q"""

import pytest

from cs238.policies import InfoAgeQuery
from cs238.simulator import ED, J3, J4, SUPPLY, HospitalGraph, Position, RewardConfig, make_scenario, run_episode
from experiments.scaling.graphs import COMMIT_EDGE, check_graph, generate_graph, shortest


@pytest.mark.parametrize("n_nodes", [20, 50, 100])
def test_generated_graphs_meet_constraints(n_nodes):
    for seed in range(10):
        edges = generate_graph(n_nodes, seed)
        assert check_graph(edges) == []
        assert len({n for e in edges for n in e}) == n_nodes
        assert 7 <= shortest(edges, SUPPLY)[ED] <= 15


def test_same_seed_same_graph_and_different_seeds_differ():
    assert generate_graph(50, 3) == generate_graph(50, 3)
    assert generate_graph(50, 3) != generate_graph(50, 4)


def test_checker_rejects_shortcut_around_commitment_edge():
    edges = generate_graph(20, 0)
    dist = shortest(edges, SUPPLY)
    # Link J3's predecessor on the shortest route straight to J4 with length 1.
    # This bypasses the length-3 commitment edge.
    neighbours = [b if a == J3 else a for a, b in edges if J3 in (a, b) and J4 not in (a, b)]
    pred = min(neighbours, key=lambda n: dist[n])
    edges[(pred, J4)] = 1
    assert "commitment edge not on a shortest SUPPLY->ED route" in check_graph(edges)


def test_checker_rejects_extra_terminal_edge():
    edges = generate_graph(20, 0)
    edges[(J3, ED)] = 3
    assert any("ED must have exactly one edge" in p for p in check_graph(edges))


def test_simulator_and_planner_agree_with_custom_graph():
    """The simulator's own shortest-route time must match the generator's."""
    edges = generate_graph(20, 1)
    g = HospitalGraph(edges=edges, commit_edge=COMMIT_EDGE)
    assert g.time_to(Position(SUPPLY), ED) == shortest(edges, SUPPLY)[ED]
    r = run_episode(InfoAgeQuery(3), make_scenario(0, 20), g, RewardConfig(reversal_cost=10))
    assert r.outcome is not None


def test_policy_names_match_runner():
    from experiments.scaling.run import POLICY_NAMES, make_policies
    assert tuple(p.name for p in make_policies(RewardConfig())) == POLICY_NAMES


def test_summary_logs_setup_timeouts():
    from experiments.scaling.run import POLICY_NAMES, summarize
    graphs = [{"graph_size": "50", "status": "ok"},
              {"graph_size": "50", "status": "setup_timeout:belief_planner"}]
    rows = [{"graph_size": "50", "graph_id": "0", "policy": name, "total_reward": "1",
             "success": "1", "incorrect_delivery": "0", "query_count": "0", "reversals": "0",
             "decision_ms": "0"} for name in POLICY_NAMES if name != "belief_planner"]
    out = {r["policy"]: r for r in summarize(rows, graphs)}
    assert set(out) == set(POLICY_NAMES)
    assert out["belief_planner"]["episodes"] == 0 and out["belief_planner"]["setup_timeouts"] == 1
    assert out["qmdp"]["setup_timeouts"] == 0 and out["qmdp"]["episodes"] == 1


def test_solver_episodes_are_deterministic_and_share_scenarios():
    from cs238.request_model import DELAY_PROBS, T_Z
    from experiments.scaling import solvers
    from cs238.simulator import make_scenario
    assert solvers.get_scenario(3).__dict__ == make_scenario(3, 20, T_Z, DELAY_PROBS).__dict__
    for job in [("pomcp", 20, 0, 3, 50, (100.0, "to_ed")), ("despot", 20, 0, 3, 10, (0.0, "to_ed"))]:
        a, b = solvers.run_online(job), solvers.run_online(job)
        assert a["total_reward"] == b["total_reward"] and a["outcome"] == b["outcome"]
        assert (a["graph_size"], a["graph_id"], a["seed"]) == (20, 0, 3)
