"""Run the three baselines on the main grid and save episode rows.

Grid, seeds and scenarios match run_ablation.py, so rows pair with the
commitment-policy rows by seed. Each (delay profile, seed) scenario is shared
by all policies and reversal costs.
"""

import argparse

from cs238.policies import InfoAgeQuery, NeverQuery, PeriodicQuery
from cs238.request_model import T_Z
from cs238.simulator import HospitalGraph, RewardConfig, make_scenario, run_episode
from experiments.common import (DELAY_PROFILES, EPISODE_FIELDS, EVALUATION_SEEDS, HORIZON,
                                RESULTS, REVERSAL_COSTS, SMOKE_SEEDS, TimedPolicy, episode_row,
                                write_csv)

POLICY_NAMES = ("never_query", "periodic_3", "info_age_3")
OUT = RESULTS / "baseline_sweep"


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Seeds 0-19, written to the smoke/ subfolder.")
    smoke = parser.parse_args().smoke
    seeds = SMOKE_SEEDS if smoke else EVALUATION_SEEDS
    out = OUT / "smoke" if smoke else OUT
    rows = evaluate(seeds)
    validate(rows, seeds)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "episodes.csv", rows, EPISODE_FIELDS)
    print(f"Verified {len(rows)} episode rows ({len(seeds)} seeds per cell) and wrote {out / 'episodes.csv'}")


if __name__ == "__main__":
    main()
