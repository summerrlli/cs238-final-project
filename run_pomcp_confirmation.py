"""Repeat the main solver comparison on new scenarios and a separate search RNG."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np

from belief_planner import BeliefPlanner
from checkpoint import run_resumable
from pomcp import POMCPPolicy
from run_planner_benchmark import DELAY_PROFILES, EPISODE_FIELDS, HORIZON, TimedPolicy
from run_pomcp import chosen_setting, write_csv
from scaling.solvers import episode_row
from simulator import HospitalGraph, RewardConfig, make_scenario, run_episode

GRAPH = HospitalGraph()
REVERSAL = 10
SEEDS = range(2000, 2500)
BUDGETS = (1000, 10000)
SEARCH_STREAM = 20261203
FIELDS = [*EPISODE_FIELDS, "policy_seed"]


@lru_cache(maxsize=None)
def exact_policy(profile):
    policy = BeliefPlanner(DELAY_PROFILES[profile], RewardConfig(reversal_cost=REVERSAL), HORIZON)
    policy.setup(GRAPH)
    return policy


def evaluate(job):
    profile, seed, budget, exploration, rollout = job
    delay = DELAY_PROFILES[profile]
    rewards = RewardConfig(reversal_cost=REVERSAL)
    policy_seed = None
    if budget:
        # Simulator RNG uses spawned streams from the scenario seed alone.
        policy_seed = int(np.random.SeedSequence([seed, SEARCH_STREAM]).generate_state(1)[0])
        policy = POMCPPolicy(delay, rewards, HORIZON, n_sims=budget, c=exploration,
                             rollout=rollout, seed=policy_seed)
        policy.setup(GRAPH)
    else:
        policy = exact_policy(profile)
    timed = TimedPolicy(policy)
    episode = run_episode(timed, make_scenario(seed, HORIZON, delay_probs=delay), GRAPH, rewards)
    row = episode_row(timed.name, episode, timed, 7, 0, seed)
    return {**row, "delay_profile": profile, "reversal_cost": REVERSAL,
            "policy_seed": policy_seed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budget", type=int, choices=(0, *BUDGETS), nargs="+",
                        default=[0, *BUDGETS], help="0 runs the exact planner")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for budget in args.budget:
        exploration, rollout = chosen_setting(budget) if budget else (None, None)
        tag = f"pomcp_{budget}" if budget else "exact"
        print(f"{tag}: exploration={exploration}, rollout={rollout}", flush=True)
        jobs = [(profile, seed, budget, exploration, rollout)
                for profile in DELAY_PROFILES for seed in SEEDS]
        rows = run_resumable(evaluate, jobs, job_key=lambda j: j[:2],
                             row_key=lambda r: (r["delay_profile"], r["seed"]),
                             path=args.out / f"{tag}_partial.jsonl", workers=args.workers)
        write_csv(args.out / f"{tag}_episodes.csv", rows, FIELDS)


if __name__ == "__main__":
    main()
