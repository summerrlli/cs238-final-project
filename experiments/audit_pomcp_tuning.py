"""Complete the original exploration-constant and rollout sweep at 10,000 simulations."""

import argparse
import csv
from itertools import product
from pathlib import Path

from cs238.pomcp import ROLLOUTS
from experiments.checkpoint import run_resumable
from experiments.common import TUNE_SEEDS, summarize, write_csv
from experiments.run_pomcp import TUNE_C, run_one, tuning_path

BUDGET = 10000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with tuning_path(BUDGET).open(newline="") as stream:
        saved = list(csv.DictReader(stream))
    complete = {(float(row["c"]), row["rollout"]) for row in saved}
    if len(complete) != len(saved) or any(int(row["episodes"]) != len(TUNE_SEEDS) for row in saved):
        raise ValueError("Original tuning summary contains incomplete or duplicate configurations")
    missing = set(product(TUNE_C, ROLLOUTS)) - complete
    jobs = [("default", 10, seed, BUDGET, c, rollout)
            for c, rollout in sorted(missing) for seed in TUNE_SEEDS]
    rows = run_resumable(
        run_one, jobs, job_key=lambda job: (job[4], job[5], job[2]),
        row_key=lambda row: (row["c"], row["rollout"], row["seed"]),
        path=args.out / "tuning_extension_partial.jsonl", workers=args.workers,
    )
    new = summarize(rows, ["rollout", "c"])
    for row in saved:
        row["source"] = "archived_summary"
    for row in new:
        row["source"] = "tuning_extension"
    combined = sorted(saved + new, key=lambda row: -float(row["mean_reward"]))
    write_csv(args.out / "tuning_10000_complete.csv", combined, list(combined[0]))
    if rows:
        write_csv(args.out / "tuning_10000_extension_episodes.csv", rows, list(rows[0]))
    print(f"Completed {len(combined)} configurations. Highest mean: {combined[0]}", flush=True)


if __name__ == "__main__":
    main()
