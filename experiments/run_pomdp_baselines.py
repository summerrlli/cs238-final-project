"""Run the QMDP and myopic-VOI baselines on the shared grid.

Usage:
    python -m experiments.run_pomdp_baselines --smoke   # default delay, c_rev 10, seeds 0-19
    python -m experiments.run_pomdp_baselines           # 9 cells x 500 seeds x 2 policies = 9,000 rows

Writes results/pomdp_baselines/{episodes,summary,setup_times}.csv (smoke/ for --smoke).
Table-building time goes in setup_times.csv, not decision_ms.
"""

import argparse
from time import perf_counter_ns

import numpy as np

from cs238.pomdp_baselines import QMDPPolicy, VOIMyopicPolicy
from cs238.simulator import HospitalGraph, RewardConfig, make_scenario, run_episode
from experiments.common import (DELAY_PROFILES, EPISODE_FIELDS, EVALUATION_SEEDS, HORIZON,
                                RESULTS, REVERSAL_COSTS, SMOKE_SEEDS, TimedPolicy, episode_row,
                                mean_ci, write_csv)

OUT = RESULTS / "pomdp_baselines"
POLICIES = {"qmdp": QMDPPolicy, "voi_myopic": VOIMyopicPolicy}


def run_cell(profile, cost, seeds, graph):
    rewards = RewardConfig(reversal_cost=cost)
    delay_probs = DELAY_PROFILES[profile]
    scenarios = {s: make_scenario(s, HORIZON, delay_probs=delay_probs) for s in seeds}
    rows, setups = [], []
    for name, cls in POLICIES.items():
        policy = cls(delay_probs, rewards, HORIZON)
        start = perf_counter_ns()
        policy.setup(graph)
        setups.append({"delay_profile": profile, "reversal_cost": cost, "policy": name,
                       "setup_ms": (perf_counter_ns() - start) / 1e6})
        timed = TimedPolicy(policy)
        for seed, scenario in scenarios.items():
            r = run_episode(timed, scenario, graph, rewards)
            rows.append(episode_row(profile, cost, seed, r, timed, name=name))
    return rows, setups


def summarize(rows):
    out = []
    keys = sorted({(r["delay_profile"], r["reversal_cost"], r["policy"]) for r in rows})
    for profile, cost, name in keys:
        sel = [r for r in rows if (r["delay_profile"], r["reversal_cost"], r["policy"]) == (profile, cost, name)]
        mean, low, high = mean_ci([r["total_reward"] for r in sel])
        out.append({
            "delay_profile": profile, "reversal_cost": cost, "policy": name, "episodes": len(sel),
            "mean_reward": mean, "reward_ci_low": low, "reward_ci_high": high,
            "correct_delivery_rate": np.mean([r["success"] for r in sel]),
            "incorrect_delivery_rate": np.mean([r["incorrect_delivery"] for r in sel]),
            "queries": np.mean([r["query_count"] for r in sel]),
            "reversals": np.mean([r["reversals"] for r in sel]),
            "decision_ms_per_episode": np.mean([r["decision_ms"] for r in sel]),
        })
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true", help="Default delay, c_rev 10, seeds 0-19.")
    args = parser.parse_args()
    if args.smoke:
        cells, seeds, out = [("default", 10)], SMOKE_SEEDS, OUT / "smoke"
    else:
        cells = [(p, c) for p in DELAY_PROFILES for c in REVERSAL_COSTS]
        seeds, out = EVALUATION_SEEDS, OUT

    out.mkdir(parents=True, exist_ok=True)
    graph = HospitalGraph()
    rows, setups = [], []
    for profile, cost in cells:
        cell_rows, cell_setups = run_cell(profile, cost, seeds, graph)
        rows += cell_rows
        setups += cell_setups

    keys = [(r["delay_profile"], r["reversal_cost"], r["seed"], r["policy"]) for r in rows]
    expected = len(cells) * len(seeds) * len(POLICIES)
    if len(keys) != len(set(keys)) or len(keys) != expected:
        raise RuntimeError(f"expected {expected} unique rows, got {len(keys)} ({len(set(keys))} unique)")

    summary = summarize(rows)
    for s in summary:
        print(f"{s['delay_profile']:>9} c_rev={s['reversal_cost']:>2} {s['policy']:<10} "
              f"reward {s['mean_reward']:7.2f} [{s['reward_ci_low']:.2f}, {s['reward_ci_high']:.2f}]  "
              f"correct {s['correct_delivery_rate']:.3f}  queries {s['queries']:.2f}")
    write_csv(out / "episodes.csv", rows, EPISODE_FIELDS)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "setup_times.csv", setups)
    print(f"verified {len(rows)} unique rows -> {out / 'episodes.csv'}")


if __name__ == "__main__":
    main()
