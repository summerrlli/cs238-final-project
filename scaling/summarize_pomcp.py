"""Verify paired scaling results and resample the crossed layout/seed design."""

import csv
from pathlib import Path

import numpy as np


SCALE = Path(__file__).resolve().parents[1] / "results" / "scaling"
OUT = SCALE / "solvers"
SIZES = (20, 50, 100)
LAYOUTS = range(10)
SEEDS = range(1000, 1200)
DRAWS = 2000


def index_episodes(path, policy, *, single_policy=False):
    expected = {(size, layout, seed) for size in SIZES for layout in LAYOUTS for seed in SEEDS}
    rows = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["policy"] != policy:
                if single_policy:
                    raise ValueError(f"Unexpected policy {row['policy']} in {path}")
                continue
            key = int(row["graph_size"]), int(row["graph_id"]), int(row["seed"])
            if key in rows or key not in expected:
                raise ValueError(f"Duplicate or unexpected episode key {key} in {path}")
            if row["delay_profile"] != "default" or int(row["reversal_cost"]) != 10:
                raise ValueError(f"Unexpected experiment settings at {key} in {path}")
            if not all(np.isfinite(float(row[field])) for field in ("total_reward", "decision_ms")):
                raise ValueError(f"Non-finite reward or timing at {key} in {path}")
            if row["success"] not in ("0", "1"):
                raise ValueError(f"Invalid success indicator at {key} in {path}")
            rows[key] = row
    missing = expected - rows.keys()
    if missing:
        raise ValueError(f"{len(missing)} episode keys are missing from {path}")
    return rows


def matrix(rows, size, field):
    return np.array([[float(rows[size, layout, seed][field]) for seed in SEEDS]
                     for layout in LAYOUTS])


def write_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    pomcp = index_episodes(
        OUT / "pomcp_1000_episodes.csv", "pomcp_to_ed_1000", single_policy=True
    )
    planner = index_episodes(SCALE / "episodes.csv", "belief_planner")
    rng = np.random.default_rng(20261203)
    sampled_seeds = rng.integers(len(SEEDS), size=(DRAWS, len(SEEDS)))
    by_size, by_layout = [], []
    for size in SIZES:
        reward = matrix(pomcp, size, "total_reward")
        exact = matrix(planner, size, "total_reward")
        difference = reward - exact
        sampled_layouts = rng.integers(len(LAYOUTS), size=(DRAWS, len(LAYOUTS)))
        replicates = difference[sampled_layouts[:, :, None], sampled_seeds[:, None, :]]
        lower, upper = np.quantile(replicates.mean(axis=(1, 2)), (0.025, 0.975))
        by_size.append({
            "graph_size": size,
            "layouts": len(LAYOUTS),
            "paired_episodes": difference.size,
            "pomcp_mean_reward": reward.mean(),
            "exact_mean_reward": exact.mean(),
            "pomcp_minus_exact": difference.mean(),
            "crossed_ci95_low": lower,
            "crossed_ci95_high": upper,
            "pomcp_correct_delivery_rate": matrix(pomcp, size, "success").mean(),
            "exact_correct_delivery_rate": matrix(planner, size, "success").mean(),
            "pomcp_decision_ms_per_episode": matrix(pomcp, size, "decision_ms").mean(),
        })
        by_layout.extend({
            "graph_size": size,
            "graph_id": layout,
            "paired_episodes": len(SEEDS),
            "pomcp_mean_reward": reward[layout].mean(),
            "exact_mean_reward": exact[layout].mean(),
            "pomcp_minus_exact": difference[layout].mean(),
        } for layout in LAYOUTS)
        print(f"{size:3d} nodes: POMCP {reward.mean():.3f}, exact {exact.mean():.3f}, "
              f"paired gap {difference.mean():+.3f} [{lower:+.3f}, {upper:+.3f}]")
    write_table(OUT / "pomcp_1000_by_size.csv", by_size)
    write_table(OUT / "pomcp_1000_by_layout.csv", by_layout)


if __name__ == "__main__":
    main()
