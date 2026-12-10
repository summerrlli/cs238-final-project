"""Paired tests of the outcome-aware commitment rule against every other cheap policy.

    python writeup/juli/heuristic_tests.py

Reads the committed episode files (no new episodes) and writes
writeup/juli/heuristic_tests.csv: for each setting and each comparison policy,
the mean paired difference (outcome-aware minus other) over seeds 1000-1499
with a 95% percentile bootstrap interval (the shared 2,000 seed resamples).
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.common import bootstrap_draws  # noqa: E402

SOURCES = {
    "periodic_3": "results/baseline_sweep/episodes.csv",
    "info_age_3": "results/baseline_sweep/episodes.csv",
    "never_query": "results/baseline_sweep/episodes.csv",
    "commitment_full": "results/ablation/episodes.csv",
    "commitment_v2_full": "results/ablation_v2/episodes.csv",
    "voi_myopic": "results/pomdp_baselines/episodes.csv",
}
TARGET = "commitment_v2_full"
SETTINGS = [(d, c) for d in ("immediate", "default", "fixed_3") for c in ("0", "10", "20")]


def load():
    reward = defaultdict(dict)  # (policy, delay, cost) -> {seed: reward}
    for policy, path in SOURCES.items():
        for row in csv.DictReader(open(ROOT / path)):
            if row["policy"] == policy:
                reward[(policy, row["delay_profile"], row["reversal_cost"])][int(row["seed"])] = float(row["total_reward"])
    return reward


def main():
    reward, rows = load(), []
    for delay, cost in SETTINGS:
        target = reward[(TARGET, delay, cost)]
        seeds = sorted(target)
        assert seeds == list(range(1000, 1500)), (delay, cost)
        idx = bootstrap_draws(len(seeds))
        for other in SOURCES:
            if other == TARGET:
                continue
            o = reward[(other, delay, cost)]
            assert sorted(o) == seeds, (other, delay, cost)
            diff = np.array([target[s] - o[s] for s in seeds])
            boot = diff[idx].mean(axis=1)
            rows.append({"delay_profile": delay, "reversal_cost": cost, "other": other,
                         "target_mean": np.mean([target[s] for s in seeds]),
                         "other_mean": np.mean([o[s] for s in seeds]),
                         "diff": diff.mean(), "ci_low": np.percentile(boot, 2.5),
                         "ci_high": np.percentile(boot, 97.5)})
    out = Path(__file__).with_name("heuristic_tests.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        sig = "*" if r["ci_low"] > 0 or r["ci_high"] < 0 else " "
        print(f"{r['delay_profile']:9s} {r['reversal_cost']:>2s} vs {r['other']:18s} "
              f"{r['diff']:7.2f} [{r['ci_low']:7.2f}, {r['ci_high']:7.2f}] {sig}")


if __name__ == "__main__":
    main()
