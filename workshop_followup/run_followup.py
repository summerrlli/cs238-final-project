"""Exact one-query and matched checkpoint follow-up for CS238."""

import argparse
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

from belief_planner import BeliefPlanner
from commitment_policy import CommitmentPolicy
from commitment_policy_v2 import CommitmentPolicyV2
from policies import NeverQuery, navigate
from request_model import ACT
from simulator import (
    ALT, ED, EDGES, J1, J2, J3, J4, MOVE, QUERY, SUPPLY, Action, HospitalGraph,
    Position, RewardConfig, make_scenario, run_episode,
)


HORIZON = 20
REWARDS = RewardConfig(query_cost=5, reversal_cost=10, lateness_cost=4)
STATE = (2, Position(J2), ACT, 0)
LAWS = {"A": {0: 0.5, 5: 0.5}, "B": {0: 0.5, 3: 0.25, 7: 0.25}}
EVAL_SEEDS = range(1000, 1500)


class NoNewQueries(BeliefPlanner):
    """Use the published Bellman backup, with future QUERY actions disabled."""

    def legal_actions(self, pos, pending):
        return [action for action in super().legal_actions(pos, pending) if action.kind != QUERY]


class OneQueryPlanner(NoNewQueries):
    """Leave one query available until it is used, including when deferring now."""

    name = "exact_one_query"

    def __init__(self, delays):
        super().__init__(delays, REWARDS, HORIZON)
        self.best_with_query = lru_cache(maxsize=None)(self._best_with_query)

    def _best_with_query(self, t, pos, status, sample_time):
        return max(self.q_one(t, pos, status, sample_time, a)
                   for a in BeliefPlanner.legal_actions(self, pos, None))

    def q_one(self, t, pos, status, sample_time, action):
        # Forcing QUERY in this backup spends the sole query. Its report can
        # still arrive, and the published backup integrates over its contents.
        without_later_queries = self.q_value(t, pos, status, sample_time, None, action)
        if action.kind == QUERY or t + 1 == self.H:
            return without_later_queries
        next_pos = self.advance(pos, action.target)[0] if action.kind == MOVE else pos
        if action.kind == MOVE and next_pos.at_node and next_pos.u in self.graph.terminals:
            return without_later_queries

        # A non-query action leaves the last report unchanged and saves the
        # budget. Replace V(no query) with V(one query) at that successor.
        next_state = (t + 1, next_pos, status, sample_time)
        continuation_without_query = self.value(*next_state, None)
        continuation_with_query = self.best_with_query(*next_state)
        return without_later_queries + self.gamma * (continuation_with_query - continuation_without_query)

    def act(self, obs, graph):
        if obs.queries_sent or obs.query_pending:
            return super().act(obs, graph)
        state = (obs.t, obs.position, obs.last_report.status, obs.last_report.sample_time)
        return max(BeliefPlanner.legal_actions(self, obs.position, None),
                   key=lambda action: self.q_one(*state, action))


class FixedCheckpoint:
    def __init__(self, node):
        self.node = node
        self.name = f"one_query_{node.lower()}"

    def reset(self):
        pass

    def act(self, obs, graph):
        if obs.position == Position(self.node) and obs.queries_sent == 0:
            return Action(QUERY)
        return navigate(obs, graph)


class LimitedRule:
    def __init__(self, policy, name):
        self.policy = policy
        self.name = name

    def reset(self):
        self.policy.reset()

    def act(self, obs, graph):
        if obs.queries_sent:
            return navigate(obs, graph)
        return self.policy.act(obs, graph)


class SharedPrefix:
    """Reach J2 at time 2 under the same two moves for every policy."""

    def __init__(self, policy):
        self.policy = policy
        self.name = policy.name

    def reset(self):
        self.policy.reset()

    def act(self, obs, graph):
        if obs.t < STATE[0]:
            return Action(MOVE, (J1, J2)[obs.t])
        return self.policy.act(obs, graph)


def graph_conditions():
    original = HospitalGraph()
    closed_edges = {edge: duration for edge, duration in EDGES.items()
                    if frozenset(edge) != frozenset((J4, ALT))}
    closed = HospitalGraph(edges=closed_edges, commit_edge=(J3, J4))
    for node in (SUPPLY, J1, J2, J3):
        for goal in (SUPPLY, ED, ALT):
            assert original.time_to(Position(node), goal) == closed.time_to(Position(node), goal)
    assert original.time_to(Position(J4), ALT) == 4
    assert closed.time_to(Position(J4), ALT) == 6
    return {"open": original, "removed": closed}


def decision_rows(geometry, law, unrestricted, one_query):
    actions = unrestricted.legal_actions(STATE[1], None)
    full = {a: unrestricted.q_value(*STATE, None, a) for a in actions}
    limited = {a: one_query.q_one(*STATE, a) for a in actions}
    assert all(limited[action] <= full[action] + 1e-9 for action in actions)
    rows = []
    for name, values in (("unrestricted", full), ("one_query", limited)):
        best_nonquery = max((a for a in actions if a.kind != QUERY), key=values.__getitem__)
        query = Action(QUERY)
        rows.append({"detour": geometry, "delay_law": law, "budget": name,
                     "query_value": values[query], "best_nonquery_action": str(best_nonquery),
                     "best_nonquery_value": values[best_nonquery],
                     "query_advantage": values[query] - values[best_nonquery],
                     "optimal_action": str(max(actions, key=values.__getitem__))})
    return rows


def checkpoint_rows(geometry, law, delays, graph, planner, scenarios):
    policies = (
        NeverQuery(), FixedCheckpoint(J2), FixedCheckpoint(J3),
        LimitedRule(CommitmentPolicy(REWARDS, delays), "eq2_one_query"),
        LimitedRule(CommitmentPolicyV2(REWARDS, delays, info_age_threshold=3), "v2_one_query"),
        planner,
    )
    rows = []
    for seed, scenario in scenarios.items():
        for policy in policies:
            result = run_episode(SharedPrefix(policy), scenario, graph, REWARDS)
            assert result.query_count <= 1
            prefix_reward = sum(step["reward"] for step in result.trace if step["t"] < STATE[0])
            rows.append({"detour": geometry, "delay_law": law, "seed": seed, "policy": policy.name,
                         "reward_from_j2": result.total_reward - prefix_reward,
                         "query_count": result.query_count, "correct_delivery": int(result.success),
                         "incorrect_delivery": int(result.incorrect_delivery), "outcome": result.outcome})
    return rows


def summarize(rows):
    groups = {}
    for row in rows:
        key = (row["detour"], row["delay_law"], row["policy"])
        groups.setdefault(key, []).append(row)
    return [{"detour": detour, "delay_law": law, "policy": policy, "episodes": len(group),
             "mean_reward_from_j2": np.mean([r["reward_from_j2"] for r in group]),
             "mean_queries": np.mean([r["query_count"] for r in group]),
             "correct_delivery_rate": np.mean([r["correct_delivery"] for r in group]),
             "incorrect_delivery_rate": np.mean([r["incorrect_delivery"] for r in group])}
            for (detour, law, policy), group in groups.items()]


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    seeds = range(20) if args.smoke else EVAL_SEEDS
    all_scenarios = {name: {seed: make_scenario(seed, HORIZON, delay_probs=delays) for seed in seeds}
                     for name, delays in LAWS.items()}
    decisions, episodes = [], []
    for geometry, graph in graph_conditions().items():
        for law, delays in LAWS.items():
            assert sum(d * p for d, p in delays.items()) == 2.5
            assert sum(p for d, p in delays.items() if d <= 2) == 0.5
            unrestricted = BeliefPlanner(delays, REWARDS, HORIZON)
            unrestricted.setup(graph)
            planner = OneQueryPlanner(delays)
            planner.setup(graph)
            decisions.extend(decision_rows(geometry, law, unrestricted, planner))
            episodes.extend(checkpoint_rows(geometry, law, delays, graph, planner, all_scenarios[law]))
    keys = {(r["detour"], r["delay_law"], r["seed"], r["policy"]) for r in episodes}
    assert len(episodes) == len(keys) == 2 * 2 * len(seeds) * 6
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "decision_values.csv", decisions)
    write_csv(args.output_dir / "checkpoint_episodes.csv", episodes)
    write_csv(args.output_dir / "checkpoint_summary.csv", summarize(episodes))
    for row in decisions:
        print(f"{row['detour']:7} {row['delay_law']} {row['budget']:12} "
              f"{row['query_advantage']:+.9f}  {row['optimal_action']}")
    print(f"Verified {len(episodes):,} checkpoint episodes")


if __name__ == "__main__":
    main()
