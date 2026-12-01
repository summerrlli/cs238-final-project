"""Run the three baselines under the paired ablation settings and save episode rows.

Settings match run_ablation.py on experiments/ablation (commit 3042839): horizon 20,
T_Z, seeds 1000-1499, reversal costs 0/10/20, and the immediate/default/fixed_3
delay profiles. One scenario per (delay profile, seed) is shared by every policy
and reversal cost, so rows pair with Summer's commitment-policy rows by seed.
"""

import argparse
import csv
from pathlib import Path
from time import perf_counter_ns

from policies import InfoAgeQuery, NeverQuery, PeriodicQuery
from request_model import DELAY_PROBS, T_Z
from simulator import HospitalGraph, RewardConfig, make_scenario, run_episode


HORIZON = 20
EVALUATION_SEEDS = range(1000, 1500)
SMOKE_SEEDS = range(20)
DELAY_PROFILES = {
    "immediate": {0: 1.0},
    "default": DELAY_PROBS,
    "fixed_3": {3: 1.0},
}
REVERSAL_COSTS = (0, 10, 20)
POLICY_NAMES = ("never_query", "periodic_3", "info_age_3")
EPISODE_FIELDS = (
    "delay_profile", "reversal_cost", "seed", "policy", "outcome", "total_reward",
    "travel_steps", "query_count", "reversals", "success", "incorrect_delivery",
    "unnecessary_travel_after_invalid", "episode_steps", "decision_ms",
)
OUT = Path(__file__).parent / "results" / "baseline_sweep"


class TimedPolicy:
    """Times only policy.act, as in run_ablation.py."""

    def __init__(self, policy):
        self.policy = policy
        self.name = policy.name

    def reset(self):
        self.policy.reset()
        self.decision_ns = 0

    def act(self, obs, graph):
        start = perf_counter_ns()
        action = self.policy.act(obs, graph)
        self.decision_ns += perf_counter_ns() - start
        return action


def episode_row(profile, cost, seed, result, policy):
    return {
        "delay_profile": profile, "reversal_cost": cost, "seed": seed,
        "policy": policy.name, "outcome": result.outcome, "total_reward": result.total_reward,
        "travel_steps": result.travel_steps, "query_count": result.query_count,
        "reversals": result.reversals, "success": int(result.success),
        "incorrect_delivery": int(result.incorrect_delivery),
        "unnecessary_travel_after_invalid": result.unnecessary_travel_after_invalid,
        "episode_steps": result.steps, "decision_ms": policy.decision_ns / 1_000_000,
    }


def evaluate(seeds):
    graph = HospitalGraph()
    policies = [TimedPolicy(p) for p in (NeverQuery(), PeriodicQuery(3), InfoAgeQuery(3))]
    if tuple(p.name for p in policies) != POLICY_NAMES:
        raise RuntimeError("Unexpected baseline policy names")
    rows = []
    for profile, delay_probs in DELAY_PROFILES.items():
        scenarios = {seed: make_scenario(seed, HORIZON, T_Z, delay_probs) for seed in seeds}
        for cost in REVERSAL_COSTS:
            rewards = RewardConfig(reversal_cost=cost)
            for seed, scenario in scenarios.items():
                for policy in policies:
                    result = run_episode(policy, scenario, graph=graph, rewards=rewards, T=T_Z)
                    rows.append(episode_row(profile, cost, seed, result, policy))
            print(f"{profile:9} cost {cost:2} | {len(seeds)} seeds x {len(policies)} policies",
                  flush=True)
    return rows


def validate(rows, seeds):
    keys = [(r["delay_profile"], r["reversal_cost"], r["seed"], r["policy"]) for r in rows]
    expected = {(profile, cost, seed, policy) for profile in DELAY_PROFILES
                for cost in REVERSAL_COSTS for seed in seeds for policy in POLICY_NAMES}
    if len(set(keys)) != len(keys):
        raise RuntimeError("Duplicate episode keys")
    if set(keys) != expected:
        raise RuntimeError("Missing or unexpected episode keys")
    for profile in DELAY_PROFILES:
        for cost in REVERSAL_COSTS:
            for policy in POLICY_NAMES:
                cell = {r["seed"] for r in rows if (r["delay_profile"], r["reversal_cost"],
                                                    r["policy"]) == (profile, cost, policy)}
                if cell != set(seeds):
                    raise RuntimeError(f"Cell {profile}/{cost}/{policy} has {len(cell)} seeds")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Use pilot seeds and a separate output folder.")
    smoke = parser.parse_args().smoke
    seeds = SMOKE_SEEDS if smoke else EVALUATION_SEEDS
    out = OUT / "smoke" if smoke else OUT
    rows = evaluate(seeds)
    validate(rows, seeds)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, EPISODE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(rows)} episode rows ({len(seeds)} seeds per cell) and wrote {out / 'episodes.csv'}")


if __name__ == "__main__":
    main()
