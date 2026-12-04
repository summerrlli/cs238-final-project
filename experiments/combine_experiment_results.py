"""Pair commitment_full against the baselines and other policies by seed.

Usage:
    python -m experiments.combine_experiment_results --ablation-csv results/ablation/episodes.csv \\
        --planner-csv results/planner/episodes.csv --out results/baseline_sweep
    python -m experiments.combine_experiment_results --ablation-csv results/ablation/episodes.csv \\
        --planner-csv results/planner/episodes.csv \\
        --extra-csv results/ablation_v2/episodes.csv \\
        --extra-csv results/ablation_v2/no_fallback/episodes.csv@_no_fallback \\
        --extra-csv results/pomdp_baselines/episodes.csv \\
        --extra-csv results/pomcp/episodes.csv \\
        --extra-csv results/sarsop/episodes.csv

The first command is the Nov 30 comparison in results/baseline_sweep/.
The second puts all results on the shared grid in results/combined/ (the default).

Inputs are episode CSVs with the EPISODE_FIELDS header. Rows pair on
(delay_profile, reversal_cost, seed). For each cell and comparator we report
commitment_full minus the comparator in mean reward, with a 95% paired
bootstrap interval (same resamples as run_ablation.py). Delivery rates,
queries and reversals are reported too.

--extra-csv PATH[@SUFFIX] can be repeated. Each file must use new policy names.
They are added as comparators after the planner, in order.
SUFFIX is appended to that file's policy names.
Use --compare-timing only if every input CSV came from the same machine.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.common import (BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, DELAY_PROFILES, EPISODE_FIELDS,
                                EVALUATION_SEEDS, RESULTS, REVERSAL_COSTS, bootstrap_draws, write_csv)

REFERENCE = "commitment_full"
ABLATION_POLICIES = {"commitment_full", "commitment_no_term"}
BASELINE_POLICIES = ("never_query", "periodic_3", "info_age_3")
METRICS = {  # summary column -> episode column
    "mean_reward": "total_reward",
    "correct_delivery_rate": "success",
    "incorrect_delivery_rate": "incorrect_delivery",
    "mean_queries": "query_count",
    "mean_reversals": "reversals",
}
INT_FIELDS = {"reversal_cost", "seed", "travel_steps", "query_count", "reversals", "success",
              "incorrect_delivery", "unnecessary_travel_after_invalid", "episode_steps"}
FLOAT_FIELDS = {"total_reward", "decision_ms"}


def load_episodes(path, label, expected_policies=None):
    """Read an episode CSV and check its header, keys, and seed coverage."""
    with open(path, newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames) != EPISODE_FIELDS:
            raise ValueError(f"{label}: header differs from run_ablation.py:\n{reader.fieldnames}")
        rows = list(reader)
    for row in rows:
        for field in INT_FIELDS:
            row[field] = int(row[field])
        for field in FLOAT_FIELDS:
            row[field] = float(row[field])
    keys = [(r["delay_profile"], r["reversal_cost"], r["seed"], r["policy"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{label}: duplicate (delay_profile, reversal_cost, seed, policy) keys")
    policies = {r["policy"] for r in rows}
    if expected_policies is not None and policies != expected_policies:
        raise ValueError(f"{label}: policies {sorted(policies)}, expected {sorted(expected_policies)}")
    expected = {(profile, cost, seed, policy) for profile in DELAY_PROFILES
                for cost in REVERSAL_COSTS for seed in EVALUATION_SEEDS for policy in policies}
    if set(keys) != expected:
        raise ValueError(f"{label}: does not cover every delay profile, reversal cost, and seed "
                         f"{EVALUATION_SEEDS.start}-{EVALUATION_SEEDS.stop - 1} for each policy")
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    print(f"{label}: {len(rows)} rows, {len(policies)} policies x {len(DELAY_PROFILES)} delay profiles "
          f"x {len(REVERSAL_COSTS)} reversal costs x {len(EVALUATION_SEEDS)} seeds (sha256 {digest[:12]})")
    return rows, {"path": str(path), "rows": len(rows), "policies": sorted(policies), "sha256": digest}


def index_cells(rows):
    """Group rows as {(profile, cost): {policy: [rows ordered by seed]}}."""
    cells = {}
    for row in sorted(rows, key=lambda r: r["seed"]):
        cells.setdefault((row["delay_profile"], row["reversal_cost"]), {}) \
             .setdefault(row["policy"], []).append(row)
    return cells


def column(rows, field):
    return np.array([row[field] for row in rows], dtype=float)


def summarize(cells, policies, timing):
    summaries = []
    for (profile, cost), by_policy in cells.items():
        for policy in policies:
            rows = by_policy[policy]
            summary = {"delay_profile": profile, "reversal_cost": cost, "policy": policy,
                       "episodes": len(rows)}
            summary.update({name: column(rows, field).mean() for name, field in METRICS.items()})
            if timing:
                summary["mean_decision_ms"] = column(rows, "decision_ms").mean()
            summaries.append(summary)
    return summaries


def compare(cells, comparators, timing):
    seeds = len(EVALUATION_SEEDS)
    # Every cell has the same ordered seeds, so all cells share one set of resamples.
    draws = bootstrap_draws(seeds)
    comparisons = []
    for (profile, cost), by_policy in cells.items():
        full = by_policy[REFERENCE]
        for comparator in comparators:
            other = by_policy[comparator]
            if [r["seed"] for r in full] != [r["seed"] for r in other]:
                raise RuntimeError(f"Seeds do not pair in {profile}/{cost}/{comparator}")
            differences = column(full, "total_reward") - column(other, "total_reward")
            low, high = np.quantile(differences[draws].mean(axis=1), (0.025, 0.975))
            row = {"delay_profile": profile, "reversal_cost": cost, "comparator": comparator,
                   "paired_seeds": len(full),
                   "mean_reward_full": column(full, "total_reward").mean(),
                   "mean_reward_comparator": column(other, "total_reward").mean(),
                   "reward_difference": differences.mean(),
                   "reward_ci_low": low, "reward_ci_high": high}
            for name, field in list(METRICS.items())[1:]:
                row[f"{name}_full"] = column(full, field).mean()
                row[f"{name}_comparator"] = column(other, field).mean()
            if timing:
                row["mean_decision_ms_full"] = column(full, "decision_ms").mean()
                row["mean_decision_ms_comparator"] = column(other, "decision_ms").mean()
            comparisons.append(row)
    return comparisons


def write_markdown(path, comparisons, policy_summaries, inputs, timing):
    lines = ["# Commitment policy vs. baselines", "",
             f"Paired by delay profile, reversal cost, and seed ({len(EVALUATION_SEEDS)} seeds per cell). "
             f"Reward difference is {REFERENCE} minus the comparator; the interval is a 95% paired "
             f"bootstrap ({BOOTSTRAP_DRAWS} resamples, seed {BOOTSTRAP_SEED}).", "",
             "Inputs:", ""]
    lines += [f"- `{label}`: {info['rows']} rows, policies {', '.join(info['policies'])}, "
              f"sha256 `{info['sha256'][:16]}`" for label, info in inputs.items()]
    if not timing:
        lines += ["", "Decision timings are not compared: the inputs were not all measured on the same machine."]
    lines += ["", "## Paired reward differences", "",
              "| Delay | c_rev | Comparator | Full | Comparator | Diff | 95% CI |",
              "| --- | ---: | --- | ---: | ---: | ---: | --- |"]
    for row in comparisons:
        lines.append(f"| {row['delay_profile']} | {row['reversal_cost']} | {row['comparator']} | "
                     f"{row['mean_reward_full']:.2f} | {row['mean_reward_comparator']:.2f} | "
                     f"{row['reward_difference']:+.2f} | [{row['reward_ci_low']:+.2f}, {row['reward_ci_high']:+.2f}] |")
    header = "| Delay | c_rev | Policy | Reward | Correct | Incorrect | Queries | Reversals |"
    lines += ["", "## Per-policy means", "", header + (" Decision ms |" if timing else ""),
              "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |" + (" ---: |" if timing else "")]
    for row in policy_summaries:
        line = (f"| {row['delay_profile']} | {row['reversal_cost']} | {row['policy']} | "
                f"{row['mean_reward']:.2f} | {row['correct_delivery_rate']:.3f} | "
                f"{row['incorrect_delivery_rate']:.3f} | {row['mean_queries']:.2f} | {row['mean_reversals']:.3f} |")
        if timing:
            line += f" {row['mean_decision_ms']:.4f} |"
        lines.append(line)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot(path, comparisons, comparators):
    cells = list(dict.fromkeys((row["delay_profile"], row["reversal_cost"]) for row in comparisons))
    palette = ["#2466a6", "#9a4c10", "#496955", "#7a3b8f", "#a03050", "#5c6b73"]
    if len(comparators) > len(palette):
        palette = [matplotlib.colors.to_hex(c) for c in plt.get_cmap("tab20").colors]
    colors = {name: palette[i % len(palette)] for i, name in enumerate(comparators)}
    height = max(6.4, 0.06 * len(cells) * len(comparators) + 2)
    figure, axis = plt.subplots(figsize=(11, height), layout="constrained")
    offsets = np.linspace(-0.3, 0.3, len(comparators)) if len(comparators) > 1 else [0.0]
    axis.axvline(0, color="#63707e", linewidth=1, linestyle="--", zorder=1)
    for comparator, offset in zip(comparators, offsets):
        rows = [row for row in comparisons if row["comparator"] == comparator]
        y = np.array([cells.index((row["delay_profile"], row["reversal_cost"])) for row in rows]) + offset
        axis.hlines(y, [row["reward_ci_low"] for row in rows], [row["reward_ci_high"] for row in rows],
                    color=colors[comparator], linewidth=2)
        axis.scatter([row["reward_difference"] for row in rows], y, color=colors[comparator],
                     zorder=3, s=22, label=comparator)
    names = {"immediate": "Immediate", "default": "Default", "fixed_3": "Fixed 3 steps"}
    axis.set_yticks(range(len(cells)), [f"{names.get(p, p)}  ·  cost {c}" for p, c in cells])
    axis.invert_yaxis()
    axis.grid(axis="x", alpha=0.22)
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)
    axis.set_xlabel(f"Mean reward: {REFERENCE} minus comparator (95% paired bootstrap interval)")
    axis.legend(title="Comparator", frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    axis.set_title(f"Commitment policy vs. comparators · {len(EVALUATION_SEEDS)} paired seeds per setting",
                   fontsize=13)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ablation-csv", required=True, type=Path,
                        help="Commitment-policy ablation episodes, e.g. results/ablation/episodes.csv.")
    parser.add_argument("--planner-csv", type=Path, help="Belief-planner episodes, same header.")
    parser.add_argument("--baseline-csv", type=Path,
                        default=RESULTS / "baseline_sweep" / "episodes.csv")
    parser.add_argument("--out", type=Path, default=RESULTS / "combined")
    parser.add_argument("--compare-timing", action="store_true",
                        help="Include decision_ms. Only valid if all CSVs came from the same machine.")
    parser.add_argument("--extra-csv", action="append", default=[], metavar="PATH[@SUFFIX]",
                        help="Another episode CSV with new policy names. Repeatable.")
    args = parser.parse_args(argv)

    ablation, ablation_info = load_episodes(args.ablation_csv, "ablation", ABLATION_POLICIES)
    baseline, baseline_info = load_episodes(args.baseline_csv, "baseline", set(BASELINE_POLICIES))
    rows = ablation + baseline
    inputs = {"ablation": ablation_info, "baseline": baseline_info}
    comparators = list(BASELINE_POLICIES) + ["commitment_no_term"]
    if args.planner_csv:
        planner, planner_info = load_episodes(args.planner_csv, "planner")
        clash = set(planner_info["policies"]) & (ABLATION_POLICIES | set(BASELINE_POLICIES))
        if clash:
            raise ValueError(f"planner: policy names already used by other inputs: {sorted(clash)}")
        rows += planner
        inputs["planner"] = planner_info
        comparators += planner_info["policies"]
    for index, spec in enumerate(args.extra_csv, start=1):
        label = f"extra_{index}"
        path, _, suffix = str(spec).partition("@")
        extra, extra_info = load_episodes(path, label)
        if suffix:
            for row in extra:
                row["policy"] += suffix
            extra_info["policies"] = [policy + suffix for policy in extra_info["policies"]]
            extra_info["policy_suffix"] = suffix
        clash = set(extra_info["policies"]) & ({REFERENCE} | set(comparators))
        if clash:
            raise ValueError(f"{label} ({path}): policy names already used by other inputs: {sorted(clash)}")
        rows += extra
        inputs[label] = extra_info
        comparators += extra_info["policies"]

    cells = index_cells(rows)
    policies = [REFERENCE] + comparators
    policy_summaries = summarize(cells, policies, args.compare_timing)
    comparisons = compare(cells, comparators, args.compare_timing)

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "policy_summary.csv", policy_summaries)
    write_csv(args.out / "paired_comparison.csv", comparisons)
    write_markdown(args.out / "comparison_tables.md", comparisons, policy_summaries, inputs,
                   args.compare_timing)
    plot(args.out / "paired_comparison.png", comparisons, comparators)
    (args.out / "comparison_inputs.json").write_text(json.dumps(
        {"inputs": inputs, "reference": REFERENCE, "comparators": comparators,
         "bootstrap": {"seed": BOOTSTRAP_SEED, "draws": BOOTSTRAP_DRAWS},
         "timing_compared": args.compare_timing}, indent=2) + "\n")
    for row in comparisons:
        print(f"{row['delay_profile']:9} cost {row['reversal_cost']:2} | full - {row['comparator']:<18} "
              f"{row['reward_difference']:+8.3f} [{row['reward_ci_low']:+.3f}, {row['reward_ci_high']:+.3f}]")
    print(f"Wrote tables and figure to {args.out}")


if __name__ == "__main__":
    main()
