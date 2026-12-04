"""Benchmark the belief-state planner on the main grid.

Usage:
    python -m experiments.run_planner_benchmark --smoke     # default delay, c_rev 10, seeds 0-19
    python -m experiments.run_planner_benchmark             # full grid, seeds 1000-1499
    python -m experiments.run_planner_benchmark --ablation-csv PATH   # also check keys vs the ablation CSV

Writes results/planner/ (smoke/ for --smoke): episodes.csv, setup_times.csv
and summary.csv. Value-table build time goes in setup_times.csv, not decision_ms.
summary.csv has per-cell means and the planner's exact expected reward.
"""

import argparse
import csv
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from cs238.belief_planner import BeliefPlanner
from cs238.simulator import HospitalGraph, RewardConfig, make_scenario, run_episode
from experiments.common import (DELAY_PROFILES, EPISODE_FIELDS, EVALUATION_SEEDS, HORIZON,
                                RESULTS, REVERSAL_COSTS, SMOKE_SEEDS, TimedPolicy, episode_row,
                                mean_ci, write_csv)

OUT = RESULTS / "planner"


def run_cell(profile, cost, seeds, graph):
    rewards = RewardConfig(reversal_cost=cost)
    planner = BeliefPlanner(DELAY_PROFILES[profile], rewards, HORIZON)
    start = perf_counter_ns()
    exact_value = planner.setup(graph)
    setup = {"delay_profile": profile, "reversal_cost": cost,
             "setup_ms": (perf_counter_ns() - start) / 1e6,
             "states": planner.cache_size(), "exact_expected_reward": exact_value}
    timed, rows = TimedPolicy(planner), []
    for seed in seeds:
        scenario = make_scenario(seed, HORIZON, delay_probs=DELAY_PROFILES[profile])
        r = run_episode(timed, scenario, graph, rewards)
        rows.append(episode_row(profile, cost, seed, r, timed))
    return rows, setup


def summarize(rows, setup):
    mean, low, high = mean_ci([r["total_reward"] for r in rows])
    return {
        "delay_profile": setup["delay_profile"], "reversal_cost": setup["reversal_cost"],
        "episodes": len(rows), "mean_reward": mean, "reward_ci_low": low, "reward_ci_high": high,
        "exact_expected_reward": setup["exact_expected_reward"],
        "correct_delivery_rate": np.mean([r["success"] for r in rows]),
        "incorrect_delivery_rate": np.mean([r["incorrect_delivery"] for r in rows]),
        "queries": np.mean([r["query_count"] for r in rows]),
        "reversals": np.mean([r["reversals"] for r in rows]),
        "decision_ms_per_episode": np.mean([r["decision_ms"] for r in rows]),
        "setup_ms": setup["setup_ms"],
    }


def check_against_ablation(rows, path):
    """Check for one planner row per (delay_profile, reversal_cost, seed) in the ablation CSV."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames) != EPISODE_FIELDS:
            raise ValueError("header differs from the ablation CSV")
        theirs = {(r["delay_profile"], int(r["reversal_cost"]), int(r["seed"])) for r in reader}
    ours = [(r["delay_profile"], r["reversal_cost"], r["seed"]) for r in rows]
    if len(ours) != len(set(ours)) or set(ours) != theirs:
        raise ValueError("planner keys do not match the ablation CSV")
    print(f"keys match ablation CSV: {len(theirs)} (delay_profile, reversal_cost, seed)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true", help="Default delay, c_rev 10, seeds 0-19.")
    parser.add_argument("--ablation-csv", type=Path, help="Check that the keys match this ablation CSV.")
    args = parser.parse_args()
    if args.smoke and args.ablation_csv:
        parser.error("--ablation-csv checks the full grid; it cannot be used with --smoke")

    graph = HospitalGraph()
    if args.smoke:
        cells, seeds, out = [("default", 10)], SMOKE_SEEDS, OUT / "smoke"
    else:
        cells = [(p, c) for p in DELAY_PROFILES for c in REVERSAL_COSTS]
        seeds, out = EVALUATION_SEEDS, OUT
    out.mkdir(parents=True, exist_ok=True)

    rows, setups, summaries = [], [], []
    for profile, cost in cells:
        cell_rows, setup = run_cell(profile, cost, seeds, graph)
        rows += cell_rows
        setups.append(setup)
        summaries.append(summarize(cell_rows, setup))
        s = summaries[-1]
        print(f"{profile:>9} c_rev={cost:>2}: reward {s['mean_reward']:7.2f} "
              f"[{s['reward_ci_low']:.2f}, {s['reward_ci_high']:.2f}]  exact {s['exact_expected_reward']:6.2f}  "
              f"correct {s['correct_delivery_rate']:.3f}  queries {s['queries']:.2f}  "
              f"reversals {s['reversals']:.3f}  setup {s['setup_ms']:.0f} ms  "
              f"decide {s['decision_ms_per_episode']:.2f} ms/ep")

    keys = [(r["delay_profile"], r["reversal_cost"], r["seed"]) for r in rows]
    if not len(keys) == len(set(keys)) == len(cells) * len(seeds):
        raise RuntimeError("missing or duplicate rows")
    if args.ablation_csv:
        check_against_ablation(rows, args.ablation_csv)

    write_csv(out / "episodes.csv", rows, EPISODE_FIELDS)
    write_csv(out / "setup_times.csv", setups)
    write_csv(out / "summary.csv", summaries)
    print(f"wrote {len(rows)} rows to {out / 'episodes.csv'}")


if __name__ == "__main__":
    main()
