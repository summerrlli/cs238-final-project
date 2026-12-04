"""Does an urgency cost change the results? Main grid x lateness costs.

Usage:
    python -m experiments.run_lateness --smoke   # default delay, reversal cost 10, seeds 0-19
    python -m experiments.run_lateness           # 9 cells x lateness 0/1/2/4 x 7 policies x 500 seeds

Each step that ends with the request still valid (ACT or RED) costs
RewardConfig.lateness_cost. A cost of 0 gives the original rewards exactly.
belief_planner, qmdp and voi_myopic plan with this cost. The heuristics ignore it.
CommitmentPolicy's Eq. 2 uses only the reversal and query costs.

Writes results/lateness/ (smoke/ for --smoke):
    episodes.csv  EPISODE_FIELDS + lateness_cost
    summary.csv   per (delay, reversal cost, lateness, policy): reward with 95% CI,
                  correct delivery rate, queries, mean steps, mean arrival time of
                  correct ED deliveries, share of episodes querying at the J2->ALT hedge point
"""

import argparse

import numpy as np

from cs238.belief_planner import BeliefPlanner
from cs238.commitment_policy import CommitmentPolicy
from cs238.policies import InfoAgeQuery, NeverQuery, PeriodicQuery
from cs238.pomdp_baselines import QMDPPolicy, VOIMyopicPolicy
from cs238.simulator import ALT, J2, QUERY, HospitalGraph, Position, RewardConfig, make_scenario, run_episode
from experiments.common import (DELAY_PROFILES, EPISODE_FIELDS, EVALUATION_SEEDS, HORIZON,
                                INFO_AGE_THRESHOLD, RESULTS, REVERSAL_COSTS, SMOKE_SEEDS,
                                TimedPolicy, episode_row, mean_ci, write_csv)

OUT = RESULTS / "lateness"
LATENESS_COSTS = (0.0, 1.0, 2.0, 4.0)
HEDGE = str(Position(J2, ALT, 1))  # first step from J2 toward ALT


class QueryPlaces:
    """Record where the wrapped policy sends each query in the current episode."""

    def __init__(self, policy):
        self.policy, self.name, self.places = policy, policy.name, []

    def reset(self):
        self.places = []
        self.policy.reset()

    def act(self, obs, graph):
        action = self.policy.act(obs, graph)
        if action.kind == QUERY:
            self.places.append(str(obs.position))
        return action


def make_policies(delay_probs, rewards):
    planners = [BeliefPlanner(delay_probs, rewards, HORIZON),
                QMDPPolicy(delay_probs, rewards, HORIZON),
                VOIMyopicPolicy(delay_probs, rewards, HORIZON)]
    return planners + [NeverQuery(), PeriodicQuery(3), InfoAgeQuery(INFO_AGE_THRESHOLD),
                       CommitmentPolicy(rewards, delay_probs, horizon=HORIZON,
                                        info_age_threshold=INFO_AGE_THRESHOLD)]


def run_cell(profile, cost, lateness, seeds, graph):
    delay_probs = DELAY_PROFILES[profile]
    rewards = RewardConfig(reversal_cost=cost, lateness_cost=lateness)
    scenarios = {s: make_scenario(s, HORIZON, delay_probs=delay_probs) for s in seeds}
    rows = []
    for policy in make_policies(delay_probs, rewards):
        if hasattr(policy, "setup"):
            policy.setup(graph)
        places = QueryPlaces(policy)
        timed = TimedPolicy(places)
        for seed, scenario in scenarios.items():
            r = run_episode(timed, scenario, graph, rewards)
            rows.append(episode_row(profile, cost, seed, r, timed, lateness_cost=lateness,
                                    hedge_queries=places.places.count(HEDGE)))
    return rows


def summarize(rows):
    groups = {}
    for r in rows:
        key = (r["delay_profile"], r["reversal_cost"], r["lateness_cost"], r["policy"])
        groups.setdefault(key, []).append(r)
    out = []
    for (profile, cost, lateness, name), sel in groups.items():
        mean, low, high = mean_ci([r["total_reward"] for r in sel])
        ed = [r["episode_steps"] for r in sel if r["outcome"] == "delivered_correct_ED"]
        out.append({
            "delay_profile": profile, "reversal_cost": cost, "lateness_cost": lateness,
            "policy": name, "episodes": len(sel), "mean_reward": mean,
            "reward_ci_low": low, "reward_ci_high": high,
            "correct_delivery_rate": np.mean([r["success"] for r in sel]),
            "queries": np.mean([r["query_count"] for r in sel]),
            "mean_steps": np.mean([r["episode_steps"] for r in sel]),
            "correct_ed_arrival": np.mean(ed) if ed else "",
            "hedge_query_share": np.mean([r["hedge_queries"] > 0 for r in sel]),
        })
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true", help="Default delay, reversal cost 10, seeds 0-19.")
    args = parser.parse_args()
    if args.smoke:
        cells, seeds, out = [("default", 10)], SMOKE_SEEDS, OUT / "smoke"
    else:
        cells = [(p, c) for p in DELAY_PROFILES for c in REVERSAL_COSTS]
        seeds, out = EVALUATION_SEEDS, OUT
    out.mkdir(parents=True, exist_ok=True)
    graph, rows = HospitalGraph(), []
    for profile, cost in cells:
        for lateness in LATENESS_COSTS:
            rows += run_cell(profile, cost, lateness, seeds, graph)
            print(f"{profile} rev={cost} late={lateness}: {len(rows)} rows", flush=True)
    keys = [(r["delay_profile"], r["reversal_cost"], r["lateness_cost"], r["seed"], r["policy"])
            for r in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("duplicate episode keys")
    write_csv(out / "episodes.csv", rows, EPISODE_FIELDS + ("lateness_cost",), extrasaction="ignore")
    write_csv(out / "summary.csv", summarize(rows))
    print(f"done: {len(rows)} unique rows")


if __name__ == "__main__":
    main()
