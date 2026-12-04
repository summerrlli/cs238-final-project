"""Replay four reported lateness cells and audit the planner at the hedge.

Use request_model.py, simulator.py, and belief_planner.py from CS238 Git
commit 2562cf4e2fcdf7bc7f941e421d5798861f03bb0f. Keep the pinned
results/lateness/summary.csv alongside this script as pinned_lateness_summary.csv.
"""

import csv
from math import isclose
from pathlib import Path
from statistics import mean

from belief_planner import BeliefPlanner
from request_model import DELAY_PROBS
from simulator import ALT, J2, MOVE, QUERY, WAIT, HospitalGraph, Position, RewardConfig, make_scenario, run_episode


PROFILE_DELAYS = {"immediate": {0: 1.0}, "default": DELAY_PROBS}
HEDGE = Position(J2, ALT, 1)
HORIZON = 20
REVERSAL_COST = 10
SEEDS = range(1000, 1500)
OUT = Path(__file__).resolve().parent


class ObserveHedge:
    def __init__(self, policy):
        self.policy = policy
        self.name = policy.name
        self.reset()

    def reset(self):
        self.policy.reset()
        self.hedge_steps = 0
        self.hedge_queries = 0
        self.hedge_waits = 0
        self.hedge_waits_pending = 0
        self.hedge_moves_pending = 0

    def act(self, obs, graph):
        action = self.policy.act(obs, graph)
        if obs.position == HEDGE:
            self.hedge_steps += 1
            self.hedge_queries += action.kind == QUERY
            self.hedge_waits += action.kind == WAIT
            self.hedge_waits_pending += action.kind == WAIT and obs.query_pending
            self.hedge_moves_pending += action.kind == MOVE and obs.query_pending
        return action


def run_cell(profile, delays, lateness, graph, scenarios):
    rewards = RewardConfig(reversal_cost=REVERSAL_COST, lateness_cost=lateness)
    planner = BeliefPlanner(delays, rewards, HORIZON)
    planner.setup(graph)
    observed = ObserveHedge(planner)
    rows = []
    for seed in SEEDS:
        outcome = run_episode(observed, scenarios[seed], graph, rewards)
        rows.append({
            "delay_profile": profile,
            "reversal_cost": REVERSAL_COST,
            "lateness_cost": lateness,
            "seed": seed,
            "outcome": outcome.outcome,
            "total_reward": outcome.total_reward,
            "success": int(outcome.success),
            "query_count": outcome.query_count,
            "episode_steps": outcome.steps,
            "hedge_steps": observed.hedge_steps,
            "hedge_queries": observed.hedge_queries,
            "hedge_waits": observed.hedge_waits,
            "hedge_pending_waits": observed.hedge_waits_pending,
            "hedge_pending_moves": observed.hedge_moves_pending,
        })
    return rows


def summarize(rows):
    def count_episodes(field):
        return sum(row[field] > 0 for row in rows)

    size = len(rows)
    ed = [row["episode_steps"] for row in rows if row["outcome"] == "delivered_correct_ED"]
    result = {
        "delay_profile": rows[0]["delay_profile"],
        "reversal_cost": rows[0]["reversal_cost"],
        "lateness_cost": rows[0]["lateness_cost"],
        "episodes": size,
        "mean_reward": mean(row["total_reward"] for row in rows),
        "correct_deliveries": sum(row["success"] for row in rows),
        "correct_delivery_rate": mean(row["success"] for row in rows),
        "queries": mean(row["query_count"] for row in rows),
        "mean_steps": mean(row["episode_steps"] for row in rows),
        "correct_ed_deliveries": len(ed),
        "correct_ed_arrival": mean(ed),
    }
    for label, field in (("visit", "hedge_steps"), ("query", "hedge_queries"),
                         ("wait", "hedge_waits"), ("pending_wait", "hedge_pending_waits"),
                         ("pending_move", "hedge_pending_moves")):
        count = count_episodes(field)
        result.update({
            f"hedge_{label}_episodes": count,
            f"hedge_{label}_share": count / size,
            f"{field}_total": sum(row[field] for row in rows),
        })
    return result


def validate_against_branch(summaries):
    with (OUT / "pinned_lateness_summary.csv").open(newline="") as stream:
        expected = {
            (row["delay_profile"], int(row["reversal_cost"]), float(row["lateness_cost"])): row
            for row in csv.DictReader(stream) if row["policy"] == "belief_planner"
        }
    fields = ("episodes", "mean_reward", "correct_delivery_rate", "queries",
              "mean_steps", "correct_ed_arrival", "hedge_query_share")
    for row in summaries:
        key = (row["delay_profile"], row["reversal_cost"], row["lateness_cost"])
        for field in fields:
            published = float(expected[key][field])
            assert isclose(row[field], published, abs_tol=1e-9), (key, field, row[field], published)


def write_csv(filename, rows):
    with (OUT / filename).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    graph = HospitalGraph()
    audits, summaries = [], []
    for profile, delays in PROFILE_DELAYS.items():
        scenarios = {seed: make_scenario(seed, HORIZON, delay_probs=delays) for seed in SEEDS}
        for lateness in (0, 2):
            rows = run_cell(profile, delays, lateness, graph, scenarios)
            audits.extend(rows)
            summaries.append(summarize(rows))
    validate_against_branch(summaries)
    assert len(audits) == 2000
    write_csv("urgency_audit_episodes.csv", audits)
    write_csv("urgency_audit_summary.csv", summaries)


if __name__ == "__main__":
    main()
