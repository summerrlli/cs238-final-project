"""Validate solver coverage and compute paired main-grid and confirmation summaries."""

import argparse
import csv
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from run_planner_benchmark import DELAY_PROFILES, EVALUATION_SEEDS, REVERSAL_COSTS
from run_pomcp import write_csv
from run_pomcp_confirmation import GRAPH, REVERSAL, SEEDS
from run_sarsop import exact_discounted
from run_sarsop_confirmation import roundoff

ROOT = Path(__file__).resolve().parent
FULL_CELLS = set(product(DELAY_PROFILES, REVERSAL_COSTS))
FIGURE_CELLS = {(profile, REVERSAL) for profile in DELAY_PROFILES}
POMCP = tuple(f"pomcp_to_ed_{budget}" for budget in (100, 1000, 10000))
SARSOP = ("sarsop_10s", "sarsop_60s")
DESPOT = ("despot_to_ed_100", "despot_mode_mdp_1000")


def read_groups(path):
    groups = defaultdict(dict)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            cell = row["delay_profile"], int(row["reversal_cost"])
            seed, policy = int(row["seed"]), row["policy"]
            group = groups[policy, cell]
            if seed in group:
                raise ValueError(f"{path}: duplicate row for {policy}, {cell}, {seed}")
            if not np.isfinite(float(row["total_reward"])) or row["success"] not in ("0", "1"):
                raise ValueError(f"{path}: invalid reward or success at {policy}, {cell}, {seed}")
            group[seed] = row
    return groups


def merge_groups(target, groups):
    duplicate = target.keys() & groups.keys()
    if duplicate:
        raise ValueError(f"Policy/cell appears in multiple inputs: {sorted(duplicate)}")
    target.update(groups)


def check_coverage(groups, plan, seeds, *, incomplete_allowed=False):
    expected_groups = {(policy, cell) for policy, cells in plan.items() for cell in cells}
    expected_seeds = set(seeds)
    if groups.keys() - expected_groups:
        raise ValueError(f"Unexpected policy/cell pairs: {sorted(groups.keys() - expected_groups)}")
    for policy, cell in sorted(expected_groups):
        actual = set(groups.get((policy, cell), {}))
        missing, extra = expected_seeds - actual, actual - expected_seeds
        if extra or (missing and not incomplete_allowed):
            raise ValueError(f"{policy}, {cell}: {len(missing)} missing, {len(extra)} unexpected seeds")


def paired_summary(groups, seeds, reference_policy="belief_planner", policies=None):
    draws = np.random.default_rng(20261130).integers(len(seeds), size=(2000, len(seeds)))
    rows = []
    baseline = "exact" if reference_policy == "belief_planner" else "reference"
    for (policy, cell), episodes in sorted(groups.items()):
        reference = groups.get((reference_policy, cell), {})
        if policy == reference_policy or len(episodes) != len(seeds) or len(reference) != len(seeds):
            continue
        if policies is not None and policy not in policies:
            continue
        row = {"delay_profile": cell[0], "reversal_cost": cell[1], "policy": policy,
               "pairs": len(seeds)}
        if baseline != "exact":
            row["reference_policy"] = reference_policy
        for field, quantity in (("total_reward", "reward"), ("success", "correct_delivery")):
            base = np.array([float(reference[seed][field]) for seed in seeds])
            estimate = np.array([float(episodes[seed][field]) for seed in seeds])
            differences = estimate - base
            low, high = np.quantile(differences[draws].mean(axis=1), (0.025, 0.975))
            row.update({
                f"{quantity}_mean": estimate.mean(),
                f"{baseline}_{quantity}_mean": base.mean(),
                f"{quantity}_gap": differences.mean(),
                f"{quantity}_gap_ci_low": low,
                f"{quantity}_gap_ci_high": high,
            })
        row["episode_rewards_equal"] = sum(
            float(episodes[seed]["total_reward"]) == float(reference[seed]["total_reward"])
            for seed in seeds
        )
        rows.append(row)
    return rows


def archived(results, despot_path):
    groups = {}
    for folder, policies in (
        ("planner", ("belief_planner",)), ("pomcp", POMCP), ("sarsop", SARSOP)
    ):
        data = read_groups(results / folder / "episodes.csv")
        if folder == "planner":
            data = {key: rows for key, rows in data.items() if key[0] == "belief_planner"}
        check_coverage(data, dict.fromkeys(policies, FULL_CELLS), EVALUATION_SEEDS)
        merge_groups(groups, data)
    if despot_path.is_file():
        despot_groups = read_groups(despot_path)
        check_coverage(
            despot_groups, dict(zip(DESPOT, (FULL_CELLS, FIGURE_CELLS))), EVALUATION_SEEDS,
            incomplete_allowed=True,
        )
        merge_groups(groups, despot_groups)
    return groups


def confirm(fresh_dir):
    groups = {}
    for file, policy in (
        ("exact", "belief_planner"), ("pomcp_1000", POMCP[1]),
        ("pomcp_10000", POMCP[2]), ("sarsop_60", SARSOP[1]),
    ):
        data = read_groups(fresh_dir / f"{file}_episodes.csv")
        check_coverage(data, {policy: FIGURE_CELLS}, SEEDS)
        merge_groups(groups, data)
    return groups


def audit_bounds(path):
    expected = {(profile, cost, cap) for profile, cost in FULL_CELLS for cap in (10, 60)}
    recomputed_values = {cell: exact_discounted(*cell, GRAPH) for cell in FULL_CELLS}
    seen = set()
    outside = 0
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["delay_profile"], int(row["reversal_cost"]), int(row["time_limit_s"])
            if key in seen or key not in expected:
                raise ValueError(f"{path}: duplicate or unexpected bounds row {key}")
            seen.add(key)
            lo, hi, exact = (float(row[field]) for field in
                             ("lower_bound", "upper_bound", "exact_discounted_value"))
            if lo > hi or not np.isfinite((lo, hi, exact)).all():
                raise ValueError(f"{path}: invalid bounds at {key}")
            reference = recomputed_values[key[:2]]
            if not math.isclose(exact, reference, rel_tol=0, abs_tol=1e-9):
                raise ValueError(f"{path}: saved exact value {exact} differs from {reference} at {key}")
            outside += not (lo <= exact <= hi)
            # APPL prints six significant digits. Each endpoint may round by half its last digit.
            if not lo - roundoff(lo) <= exact <= hi + roundoff(hi):
                raise ValueError(f"{path}: exact discounted value outside reported bounds at {key}")
    if seen != expected:
        raise ValueError(f"{path}: missing bounds rows {sorted(expected - seen)}")
    return {"runs": len(seen), "exact_values_recomputed": len(recomputed_values),
            "within_printed_precision": len(seen),
            "within_unadjusted_reported_bounds": len(seen) - outside}


def coverage_manifest(groups, seeds, policies):
    return {
        "first_seed": seeds.start,
        "last_seed": seeds.stop - 1,
        "raw_episodes": {policy: sum(len(rows) for (name, _), rows in groups.items() if name == policy)
                         for policy in policies},
        "complete_cells": {
            policy: sum(len(rows) == len(seeds) for (name, _), rows in groups.items() if name == policy)
            for policy in policies
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fresh-dir", type=Path)
    parser.add_argument("--despot-episodes", type=Path, default=ROOT / "results/despot/episodes.csv")
    args = parser.parse_args()
    if (not args.despot_episodes.is_file()
            and args.despot_episodes != parser.get_default("despot_episodes")):
        parser.error("--despot-episodes file does not exist")
    results = ROOT / "results"
    archived_groups = archived(results, args.despot_episodes)
    datasets = [("archived_main_grid", archived_groups, EVALUATION_SEEDS,
                 ("belief_planner", *POMCP, *SARSOP, *DESPOT))]
    if args.fresh_dir:
        datasets.append(("fresh_confirmation", confirm(args.fresh_dir), SEEDS,
                         ("belief_planner", POMCP[1], POMCP[2], SARSOP[1])))
    args.out.mkdir(parents=True, exist_ok=True)
    coverage = {}
    for name, groups, seeds, policies in datasets:
        summary = paired_summary(groups, seeds)
        write_csv(args.out / f"{name}.csv", summary, list(summary[0]))
        coverage[name] = coverage_manifest(groups, seeds, policies)
    direct = [
        row for despot in DESPOT
        for row in paired_summary(archived_groups, EVALUATION_SEEDS, despot, (POMCP[-1], SARSOP[-1]))
    ]
    if direct:
        write_csv(args.out / "paired_vs_despot.csv", direct, list(direct[0]))
    coverage["despot_raw_episodes_available"] = args.despot_episodes.is_file()
    coverage["archived_sarsop_bounds"] = audit_bounds(results / "sarsop/bounds.csv")
    (args.out / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    print(json.dumps(coverage, indent=2))


if __name__ == "__main__":
    main()
