"""Time every existing policy on one machine over the main grid.

Usage:
    python -m experiments.run_timing --smoke   # seeds 0-19 -> results/timing/smoke/ (no check)
    python -m experiments.run_timing           # seeds 1000-1499, 27,000 rows

The committed decision_ms columns came from different machines, so they cannot
be compared. This reruns all six policies here on the same scenarios.
The commitment policies use info_age_threshold=3, as in run_ablation.py.
Planner setup is timed separately.

Writes only to results/timing/. Scenarios are fixed by seed, so every
non-timing column must match the committed CSVs. The check goes in
reward_check.json, and the script exits with an error on any difference.
"""

import argparse
import csv
import json
import sys
from time import perf_counter_ns

import numpy as np

from cs238.belief_planner import BeliefPlanner
from cs238.commitment_policy import CommitmentPolicy
from cs238.policies import InfoAgeQuery, NeverQuery, PeriodicQuery
from cs238.request_model import T_Z
from cs238.simulator import HospitalGraph, RewardConfig, make_scenario, run_episode
from experiments.common import (DELAY_PROFILES, EPISODE_FIELDS, EVALUATION_SEEDS, HORIZON,
                                INFO_AGE_THRESHOLD, RESULTS, REVERSAL_COSTS, ROOT, SMOKE_SEEDS,
                                TimedPolicy, episode_row, write_csv)

OUT = RESULTS / "timing"
POLICY_NAMES = ("never_query", "periodic_3", "info_age_3",
                "commitment_full", "commitment_no_term", "belief_planner")
COMMITTED = {  # policy -> committed CSV holding its main-grid rows
    "never_query": "results/baseline_sweep/episodes.csv",
    "periodic_3": "results/baseline_sweep/episodes.csv",
    "info_age_3": "results/baseline_sweep/episodes.csv",
    "commitment_full": "results/ablation/episodes.csv",
    "commitment_no_term": "results/ablation/episodes.csv",
    "belief_planner": "results/planner/episodes.csv",
}


def make_policies(rewards, delay_probs, graph):
    """Fresh policies for one cell, built the same way as the original runners."""
    planner = BeliefPlanner(delay_probs, rewards, HORIZON, T_Z)
    start = perf_counter_ns()
    exact_value = planner.setup(graph)
    setup_ms = (perf_counter_ns() - start) / 1e6
    policies = [
        NeverQuery(), PeriodicQuery(3), InfoAgeQuery(3),
        CommitmentPolicy(rewards, delay_probs, horizon=HORIZON,
                         info_age_threshold=INFO_AGE_THRESHOLD),
        CommitmentPolicy(rewards, delay_probs, commitment_weight=0, horizon=HORIZON,
                         info_age_threshold=INFO_AGE_THRESHOLD),
        planner,
    ]
    setup = {"setup_ms": setup_ms, "states": planner.cache_size(),
             "exact_expected_reward": exact_value}
    return [TimedPolicy(p) for p in policies], setup


def evaluate(seeds):
    graph = HospitalGraph()
    rows, setups = [], []
    for profile, delay_probs in DELAY_PROFILES.items():
        scenarios = {seed: make_scenario(seed, HORIZON, T_Z, delay_probs) for seed in seeds}
        for cost in REVERSAL_COSTS:
            rewards = RewardConfig(reversal_cost=cost)
            policies, setup = make_policies(rewards, delay_probs, graph)
            if tuple(p.name for p in policies) != POLICY_NAMES:
                raise RuntimeError("Unexpected policy names")
            setups.append({"delay_profile": profile, "reversal_cost": cost, **setup})
            for seed, scenario in scenarios.items():
                for policy in policies:
                    result = run_episode(policy, scenario, graph=graph, rewards=rewards, T=T_Z)
                    rows.append(episode_row(profile, cost, seed, result, policy))
            print(f"{profile:9} cost {cost:2} | {len(seeds)} seeds x {len(policies)} policies | "
                  f"planner setup {setup['setup_ms']:.0f} ms", flush=True)
    return rows, setups


def validate(rows, seeds):
    keys = [(r["delay_profile"], r["reversal_cost"], r["seed"], r["policy"]) for r in rows]
    expected = {(p, c, s, name) for p in DELAY_PROFILES for c in REVERSAL_COSTS
                for s in seeds for name in POLICY_NAMES}
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise RuntimeError("Missing or duplicate episode keys")


def summarize(rows):
    """Mean and p95 decision time per episode, by policy and cell, plus all cells."""
    groups = {}
    for row in rows:
        for cell in ((row["delay_profile"], row["reversal_cost"]), ("all", "all")):
            groups.setdefault((row["policy"], *cell), []).append(row)
    summaries = []
    for (policy, profile, cost), group in groups.items():
        ms = np.array([r["decision_ms"] for r in group])
        steps = np.array([r["episode_steps"] for r in group])
        summaries.append({
            "policy": policy, "delay_profile": profile, "reversal_cost": cost,
            "episodes": len(group), "mean_decision_ms": ms.mean(),
            "median_decision_ms": np.median(ms), "p95_decision_ms": np.quantile(ms, 0.95),
            "max_decision_ms": ms.max(), "mean_ms_per_decision": ms.sum() / steps.sum(),
        })
    order = {name: i for i, name in enumerate(POLICY_NAMES)}
    return sorted(summaries, key=lambda s: (order[s["policy"]], s["delay_profile"] == "all"))


def check_against_committed(rows):
    """Compare every non-timing column with the committed CSVs."""
    columns = [f for f in EPISODE_FIELDS if f != "decision_ms"]
    committed = {}
    for path in sorted(set(COMMITTED.values())):
        with open(ROOT / path, newline="") as stream:
            for row in csv.DictReader(stream):
                key = (row["delay_profile"], int(row["reversal_cost"]), int(row["seed"]), row["policy"])
                committed[key] = row
    report = {name: {"source": COMMITTED[name], "compared": 0, "missing": 0, "mismatched": 0,
                     "examples": []} for name in POLICY_NAMES}
    for row in rows:
        entry = report[row["policy"]]
        theirs = committed.get((row["delay_profile"], row["reversal_cost"], row["seed"], row["policy"]))
        if theirs is None:
            entry["missing"] += 1
            continue
        entry["compared"] += 1
        diffs = {c: [str(row[c]), theirs[c]] for c in columns
                 if (float(row[c]) != float(theirs[c]) if c in ("total_reward",) else str(row[c]) != theirs[c])}
        if diffs:
            entry["mismatched"] += 1
            if len(entry["examples"]) < 5:
                entry["examples"].append({"key": [row["delay_profile"], row["reversal_cost"],
                                                  row["seed"]], "diffs": diffs})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true", help="Seeds 0-19 into results/timing/smoke/.")
    smoke = parser.parse_args().smoke
    seeds = SMOKE_SEEDS if smoke else EVALUATION_SEEDS
    out = OUT / "smoke" if smoke else OUT

    rows, setups = evaluate(seeds)
    validate(rows, seeds)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "episodes.csv", rows, EPISODE_FIELDS)
    write_csv(out / "setup_times.csv", setups)
    summaries = summarize(rows)
    write_csv(out / "summary.csv", summaries)
    print(f"Verified {len(rows)} episode rows and wrote {out}")
    for s in summaries:
        if s["delay_profile"] == "all":
            print(f"  {s['policy']:<19} mean {s['mean_decision_ms']:.4f} ms/episode, "
                  f"p95 {s['p95_decision_ms']:.4f}, {s['mean_ms_per_decision']:.4f} ms/decision")
    if smoke:
        return

    report = check_against_committed(rows)
    (out / "reward_check.json").write_text(json.dumps(report, indent=2) + "\n")
    bad = False
    for name, entry in report.items():
        ok = entry["missing"] == 0 and entry["mismatched"] == 0
        bad |= not ok
        print(f"  check {name:<19} {entry['compared']} matched rows compared, "
              f"{entry['mismatched']} mismatched, {entry['missing']} missing  ({entry['source']})")
    if bad:
        sys.exit("Rerun differs from the committed CSVs; see results/timing/reward_check.json")


if __name__ == "__main__":
    main()
