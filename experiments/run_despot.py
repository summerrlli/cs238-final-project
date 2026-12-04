"""Evaluate DESPOT (despot.py) against the exact planner.

Usage:
    python -m experiments.run_despot --tune [--tune-trials N]  # pick lambda and default policy for budget N
    python -m experiments.run_despot --smoke   # chosen setting, default delay, reversal 10, seeds 0-19
    python -m experiments.run_despot           # chosen setting, main grid, seeds 1000-1499, each budget

K = 500 scenarios and xi = 0.95 follow Ye et al. (JAIR 2017, Sec. 6).
Tuning picks lambda from {0, 0.01, 0.1, 1, 10} and the default policy
(to_ed or the paper's mode-MDP). Each budget is tuned on its own, on seeds
0-199 at default delay and reversal cost 10.
The paper stops on a time limit per step. We stop after a fixed number of
explorations instead, so results do not depend on machine load.
Each episode's DESPOT is seeded with the episode seed. decision_ms is
approximate because several workers share the CPU.

Writes results/despot/ (smoke/ for --smoke): tuning_<trials>.csv,
episodes.csv and summary.csv. Full runs also save rows to
partial_<trials>.jsonl, so rerunning resumes. Saved rows are matched on the
tuned setting too, so a re-tune does not reuse old rows.
"""

import argparse
import csv
from multiprocessing import Pool

import numpy as np

from cs238.despot import DEFAULTS, DESPOTPolicy
from cs238.simulator import HospitalGraph, RewardConfig, make_scenario, run_episode
from experiments.checkpoint import run_resumable
from experiments.common import (DELAY_PROFILES, EPISODE_FIELDS, EVALUATION_SEEDS, HORIZON,
                                RESULTS, REVERSAL_COSTS, SMOKE_SEEDS, TUNE_SEEDS, TimedPolicy,
                                episode_row, summarize, write_csv)

OUT = RESULTS / "despot"
TUNE_LAMBDA = (0.0, 0.01, 0.1, 1.0, 10.0)
K = 500
XI = 0.95
BUDGETS = (100, 1000)
# 1,000 trials take ~50 s per episode on 8 workers, so they run only at reversal
# cost 10 (the solver comparison table). 100 trials run on the whole grid.
BUDGET_COSTS = {100: REVERSAL_COSTS, 1000: (10,)}
WORKERS = 8
GRAPH = HospitalGraph()


def run_one(job):
    profile, cost, seed, trials, lam, default = job
    delay_probs = DELAY_PROFILES[profile]
    rewards = RewardConfig(reversal_cost=cost)
    policy = DESPOTPolicy(delay_probs, rewards, HORIZON, K=K, max_trials=trials, lam=lam, xi=XI,
                          default=default, seed=seed)
    policy.setup(GRAPH)
    timed = TimedPolicy(policy)
    r = run_episode(timed, make_scenario(seed, HORIZON, delay_probs=delay_probs), GRAPH, rewards)
    return episode_row(profile, cost, seed, r, timed, lam=lam, max_trials=trials, default=default,
                       mean_trials=float(np.mean(policy.trials)))


def run_jobs(jobs):
    with Pool(WORKERS) as pool:
        return pool.map(run_one, jobs, chunksize=2)


def tuning_path(trials):
    return OUT / f"tuning_{trials}.csv"


def chosen_setting(trials):
    """Best (lambda, default) for this budget, from its own tuning run."""
    path = tuning_path(trials)
    if not path.exists():
        raise SystemExit(f"{path} missing: run --tune --tune-trials {trials} first")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    best = max(rows, key=lambda r: float(r["mean_reward"]))
    return float(best["lam"]), best["default"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tune", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    parser.add_argument("--budgets", type=int, nargs="+", default=list(BUDGETS))
    parser.add_argument("--tune-trials", type=int, default=BUDGETS[0])
    parser.add_argument("--tune-lambda", type=float, nargs="+", default=list(TUNE_LAMBDA))
    parser.add_argument("--tune-defaults", nargs="+", default=list(DEFAULTS))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.tune:
        jobs = [("default", 10, s, args.tune_trials, lam, d) for lam in args.tune_lambda
                for d in args.tune_defaults for s in TUNE_SEEDS]
        summary = summarize(run_jobs(jobs), ["default", "lam"])
        write_csv(tuning_path(args.tune_trials), summary)
        for r in sorted(summary, key=lambda r: -r["mean_reward"]):
            print(f"{r['default']:8s} lam={r['lam']:<5} reward={r['mean_reward']:6.2f} "
                  f"[{r['reward_ci_low']:.1f}, {r['reward_ci_high']:.1f}]")
        return

    if args.smoke:
        cells, seeds, budgets, out = [("default", 10)], SMOKE_SEEDS, [BUDGETS[0]], OUT / "smoke"
    else:
        cells, seeds, budgets, out = None, EVALUATION_SEEDS, args.budgets, OUT
    rows = []
    for trials in budgets:
        lam, default = chosen_setting(trials)
        sel = cells or [(p, cost) for p in DELAY_PROFILES
                        for cost in BUDGET_COSTS.get(trials, REVERSAL_COSTS)]
        jobs = [(p, cost, s, trials, lam, default) for p, cost in sel for s in seeds]
        if args.smoke:  # always rerun, so the smoke test exercises despot.py
            rows += run_jobs(jobs)
        else:  # saved row by row, so rerunning resumes (checkpoint.py)
            rows += run_resumable(
                run_one, jobs, job_key=lambda j: (j[0], j[1], j[2], j[4], j[5]),
                row_key=lambda r: (r["delay_profile"], r["reversal_cost"], r["seed"], r["lam"], r["default"]),
                path=OUT / f"partial_{trials}.jsonl", workers=WORKERS)
        print(f"budget {trials} (lambda={lam}, default={default}): {len(rows)} rows", flush=True)
    keys = [(r["delay_profile"], r["reversal_cost"], r["seed"], r["policy"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("duplicate episode keys")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "episodes.csv", rows, EPISODE_FIELDS, extrasaction="ignore")
    summary = summarize(rows, ["delay_profile", "reversal_cost", "policy"])
    for s in summary:  # explorations actually used per decision (search stops if the root gap closes)
        s["trials_per_decision"] = np.mean([r["mean_trials"] for r in rows if
                                            (r["delay_profile"], r["reversal_cost"], r["policy"]) ==
                                            (s["delay_profile"], s["reversal_cost"], s["policy"])])
    write_csv(out / "summary.csv", summary)
    print(f"done: {len(rows)} unique rows")


if __name__ == "__main__":
    main()
