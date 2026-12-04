"""When is querying optimal? Run from the repo root: python writeup/juli/query_structure.py

Two views of the exact planner's query rule on the hospital graph, for all
9 main-grid cells:

1. Table view. For each position on the SUPPLY->ED route, each decision time
   t the robot could be there (t >= steps from SUPPLY), with the last report
   "active" and nothing pending: the set of report ages a = t - tau at which
   QUERY is strictly optimal. We check whether that set is a threshold
   (every age >= some a*) or only a band (a contiguous range that stops
   before the oldest age).
2. Simulation view. Where (position) and at what report age the planner
   actually queries on evaluation seeds 1000-1499.

Writes writeup/juli/query_structure_{table,sim}.csv and prints a summary.
"""

import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cs238.belief_planner import BeliefPlanner  # noqa: E402
from cs238.request_model import ACT  # noqa: E402
from cs238.simulator import (J1, J2, J3, J4, QUERY, SUPPLY, HospitalGraph, Position,  # noqa: E402
                             RewardConfig, make_scenario, run_episode)
from experiments.run_planner_benchmark import (DELAY_PROFILES, EVALUATION_SEEDS, HORIZON,  # noqa: E402
                                               REVERSAL_COSTS)

# The SUPPLY->ED route; the robot can first be at ROUTE[i] at t = i.
ROUTE = [Position(SUPPLY), Position(J1), Position(J2), Position(J3), Position(J3, J4, 1),
         Position(J3, J4, 2), Position(J4)]
OUT = Path(__file__).resolve().parent


def query_ages(planner, t, pos, s=ACT):
    """Report ages a in 0..t at which QUERY is strictly better than every other
    action, with last report (s, t - a) and nothing pending."""
    ages = []
    for a in range(t + 1):
        q_query, others = None, []
        for act in planner.legal_actions(pos, None):
            q = planner.q_value(t, pos, s, t - a, None, act)
            if act.kind == QUERY:
                q_query = q
            else:
                others.append(q)
        if q_query > max(others) + 1e-9:
            ages.append(a)
    return ages


def classify(ages, t):
    if not ages:
        return "never"
    if ages != list(range(ages[0], ages[-1] + 1)):
        return "gaps"
    return "threshold" if ages[-1] == t else "band"


class QueryLog:
    """Wraps a policy and records (position, report age) at every QUERY."""

    def __init__(self, policy):
        self.policy, self.name, self.log = policy, policy.name, []

    def reset(self):
        self.policy.reset()

    def act(self, obs, graph):
        action = self.policy.act(obs, graph)
        if action.kind == QUERY:
            self.log.append((str(obs.position), obs.t - obs.last_report.sample_time))
        return action


def main():
    graph = HospitalGraph()
    table, sim = [], []
    for profile, delay_probs in DELAY_PROFILES.items():
        for cost in REVERSAL_COSTS:
            rewards = RewardConfig(reversal_cost=cost)
            planner = BeliefPlanner(delay_probs, rewards, HORIZON)
            planner.setup(graph)
            kinds = Counter()
            for i, pos in enumerate(ROUTE):
                for t in range(i, HORIZON):
                    ages = query_ages(planner, t, pos)
                    kind = classify(ages, t)
                    kinds[kind] += 1
                    table.append({"delay_profile": profile, "reversal_cost": cost,
                                  "position": str(pos), "t": t, "kind": kind,
                                  "min_age": ages[0] if ages else "",
                                  "max_age": ages[-1] if ages else ""})
            log = QueryLog(planner)
            for seed in EVALUATION_SEEDS:
                run_episode(log, make_scenario(seed, HORIZON, delay_probs=delay_probs), graph, rewards)
            for (pos, age), n in sorted(Counter(log.log).items()):
                sim.append({"delay_profile": profile, "reversal_cost": cost, "position": pos,
                            "age": age, "queries": n})
            where = Counter(p for p, _ in log.log)
            n = len(log.log)
            print(f"{profile:9s} rc={cost:2d} | (pos,t) cells: " +
                  " ".join(f"{k}={kinds[k]}" for k in ("never", "threshold", "band", "gaps")) +
                  f" | sim: {n / len(EVALUATION_SEEDS):.2f} queries/ep at " +
                  ", ".join(f"{p} {c / n:.0%}" for p, c in where.most_common(3)))
    for name, rows in (("table", table), ("sim", sim)):
        with open(OUT / f"query_structure_{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
