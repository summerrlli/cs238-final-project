"""Benchmark the belief-state planner on the shared delay x reversal-cost grid.

Usage:
    python run_planner_benchmark.py --smoke     # default delay, c_rev 10, seeds 0-19
    python run_planner_benchmark.py             # full grid, seeds 1000-1499
    python run_planner_benchmark.py --ablation-csv PATH   # also check keys vs Summer's CSV

Writes results/planner/: episodes.csv (same header as run_ablation.py),
setup_times.csv (value-table build time, kept out of decision_ms), and
summary.csv (per-cell means plus the planner's exact expected reward).
"""

import argparse
import csv
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from belief_planner import BeliefPlanner
from request_model import DELAY_PROBS
from simulator import HospitalGraph, RewardConfig, make_scenario, run_episode

HORIZON = 20
EVALUATION_SEEDS = range(1000, 1500)
SMOKE_SEEDS = range(20)
DELAY_PROFILES = {"immediate": {0: 1.0}, "default": DELAY_PROBS, "fixed_3": {3: 1.0}}
REVERSAL_COSTS = (0, 10, 20)
EPISODE_FIELDS = (
    "delay_profile", "reversal_cost", "seed", "policy", "outcome", "total_reward",
    "travel_steps", "query_count", "reversals", "success", "incorrect_delivery",
    "unnecessary_travel_after_invalid", "episode_steps", "decision_ms",
)
OUT = Path(__file__).parent / "results" / "planner"


class TimedPolicy:
    """Adds up time spent inside act() for one episode (same as run_ablation.py)."""

    def __init__(self, policy):
        self.policy, self.name = policy, policy.name

    def reset(self):
        self.policy.reset()
        self.decision_ns = 0

    def act(self, obs, graph):
        start = perf_counter_ns()
        action = self.policy.act(obs, graph)
        self.decision_ns += perf_counter_ns() - start
        return action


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
        rows.append({
            "delay_profile": profile, "reversal_cost": cost, "seed": seed,
            "policy": planner.name, "outcome": r.outcome, "total_reward": r.total_reward,
            "travel_steps": r.travel_steps, "query_count": r.query_count,
            "reversals": r.reversals, "success": int(r.success),
            "incorrect_delivery": int(r.incorrect_delivery),
            "unnecessary_travel_after_invalid": r.unnecessary_travel_after_invalid,
            "episode_steps": r.steps, "decision_ms": timed.decision_ns / 1e6,
        })
    return rows, setup


def summarize(rows, setup):
    reward = np.array([r["total_reward"] for r in rows])
    se = reward.std(ddof=1) / np.sqrt(len(reward))
    return {
        "delay_profile": setup["delay_profile"], "reversal_cost": setup["reversal_cost"],
        "episodes": len(rows), "mean_reward": reward.mean(),
        "reward_ci_low": reward.mean() - 1.96 * se, "reward_ci_high": reward.mean() + 1.96 * se,
        "exact_expected_reward": setup["exact_expected_reward"],
        "correct_delivery_rate": np.mean([r["success"] for r in rows]),
        "incorrect_delivery_rate": np.mean([r["incorrect_delivery"] for r in rows]),
        "queries": np.mean([r["query_count"] for r in rows]),
        "reversals": np.mean([r["reversals"] for r in rows]),
        "decision_ms_per_episode": np.mean([r["decision_ms"] for r in rows]),
        "setup_ms": setup["setup_ms"],
    }


def write_csv(path, rows, fields=None):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_against_ablation(rows, path):
    """One planner row for every (delay_profile, reversal_cost, seed) Summer has."""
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--ablation-csv", type=Path)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    graph = HospitalGraph()
    if args.smoke:
        cells, seeds, prefix = [("default", 10)], SMOKE_SEEDS, "smoke_"
    else:
        cells = [(p, c) for p in DELAY_PROFILES for c in REVERSAL_COSTS]
        seeds, prefix = EVALUATION_SEEDS, ""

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
    assert len(keys) == len(set(keys)) == len(cells) * len(seeds), "missing or duplicate rows"
    if args.ablation_csv and not args.smoke:
        check_against_ablation(rows, args.ablation_csv)

    write_csv(OUT / f"{prefix}episodes.csv", rows, EPISODE_FIELDS)
    write_csv(OUT / f"{prefix}setup_times.csv", setups)
    write_csv(OUT / f"{prefix}summary.csv", summaries)
    print(f"wrote {len(rows)} rows to {OUT / f'{prefix}episodes.csv'}")


if __name__ == "__main__":
    main()
