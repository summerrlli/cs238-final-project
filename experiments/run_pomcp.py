"""Evaluate POMCP (pomcp.py) against the exact planner.

Usage:
    python -m experiments.run_pomcp --tune [--tune-sims N]  # pick c and rollout for budget N on seeds 0-199
    python -m experiments.run_pomcp --smoke   # chosen setting, default delay, reversal 10, seeds 0-19
    python -m experiments.run_pomcp           # chosen setting, main grid, seeds 1000-1499, each budget

Tuning runs on seeds 0-199 at default delay and reversal cost 10.
Each budget is tuned on its own, and its best (c, rollout) by mean reward is
used for every run at that budget.
Each episode's POMCP is seeded with the episode seed, so results do not depend
on scheduling. decision_ms is approximate because several workers share the CPU.

Writes results/pomcp/ (smoke/ for --smoke): tuning_<n>.csv, episodes.csv and summary.csv.
"""

import argparse
import csv
from multiprocessing import Pool

from cs238.pomcp import ROLLOUTS, POMCPPolicy
from cs238.simulator import HospitalGraph, RewardConfig, make_scenario, run_episode
from experiments.common import (DELAY_PROFILES, EPISODE_FIELDS, EVALUATION_SEEDS, HORIZON,
                                RESULTS, REVERSAL_COSTS, SMOKE_SEEDS, TUNE_SEEDS, TimedPolicy,
                                episode_row, summarize, write_csv)

OUT = RESULTS / "pomcp"
TUNE_C = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
TUNE_SIMS = 1000
BUDGETS = (100, 1000, 10000)
WORKERS = 8
GRAPH = HospitalGraph()


def run_one(job):
    profile, cost, seed, n_sims, c, rollout = job
    delay_probs = DELAY_PROFILES[profile]
    rewards = RewardConfig(reversal_cost=cost)
    policy = POMCPPolicy(delay_probs, rewards, HORIZON, n_sims=n_sims, c=c, rollout=rollout,
                         seed=seed)
    policy.setup(GRAPH)
    timed = TimedPolicy(policy)
    r = run_episode(timed, make_scenario(seed, HORIZON, delay_probs=delay_probs), GRAPH, rewards)
    return episode_row(profile, cost, seed, r, timed, c=c, n_sims=n_sims, rollout=rollout)


def run_jobs(jobs):
    with Pool(WORKERS) as pool:
        return pool.map(run_one, jobs, chunksize=4)


def tuning_path(n_sims):
    return OUT / f"tuning_{n_sims}.csv"


def chosen_setting(n_sims):
    """Best (c, rollout) for this budget, from its own tuning run.

    c does not transfer across budgets: c=10 is best at 1,000 sims, c=100 at 10,000."""
    path = tuning_path(n_sims)
    if not path.exists():
        raise SystemExit(f"{path} missing: run --tune --tune-sims {n_sims} first")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    best = max(rows, key=lambda r: float(r["mean_reward"]))
    return float(best["c"]), best["rollout"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tune", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    parser.add_argument("--budgets", type=int, nargs="+", default=list(BUDGETS))
    parser.add_argument("--tune-sims", type=int, default=TUNE_SIMS,
                        help="simulations per decision while tuning (writes tuning_<n>.csv)")
    parser.add_argument("--tune-c", type=float, nargs="+", default=list(TUNE_C))
    parser.add_argument("--tune-rollouts", nargs="+", default=list(ROLLOUTS))
    args = parser.parse_args()
    if args.tune:
        jobs = [("default", 10, s, args.tune_sims, c, ro) for c in args.tune_c
                for ro in args.tune_rollouts for s in TUNE_SEEDS]
        summary = summarize(run_jobs(jobs), ["rollout", "c"])
        OUT.mkdir(parents=True, exist_ok=True)
        write_csv(tuning_path(args.tune_sims), summary)
        for r in sorted(summary, key=lambda r: -r["mean_reward"]):
            print(f"{r['rollout']:7s} c={r['c']:5.0f} reward={r['mean_reward']:6.2f} "
                  f"[{r['reward_ci_low']:.1f}, {r['reward_ci_high']:.1f}]")
        return

    if args.smoke:
        cells, seeds, budgets, out = [("default", 10)], SMOKE_SEEDS, [TUNE_SIMS], OUT / "smoke"
    else:
        cells = [(p, cost) for p in DELAY_PROFILES for cost in REVERSAL_COSTS]
        seeds, budgets, out = EVALUATION_SEEDS, args.budgets, OUT
    rows = []
    for n_sims in budgets:
        c, rollout = chosen_setting(n_sims)
        jobs = [(p, cost, s, n_sims, c, rollout) for p, cost in cells for s in seeds]
        rows += run_jobs(jobs)
        print(f"budget {n_sims} (c={c}, rollout={rollout}): {len(rows)} rows", flush=True)
    keys = [(r["delay_profile"], r["reversal_cost"], r["seed"], r["policy"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("duplicate episode keys")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "episodes.csv", rows, EPISODE_FIELDS, extrasaction="ignore")
    write_csv(out / "summary.csv", summarize(rows, ["delay_profile", "reversal_cost", "policy"]))
    print(f"done: {len(rows)} unique rows")


if __name__ == "__main__":
    main()
