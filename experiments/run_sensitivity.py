"""Run one-factor sensitivity sweeps on matched CS238 scenarios."""

import argparse
from dataclasses import dataclass, replace
from time import perf_counter_ns

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cs238.belief_planner import BeliefPlanner
from cs238.commitment_policy_v2 import CommitmentPolicyV2
from cs238.policies import InfoAgeQuery, NeverQuery, PeriodicQuery
from cs238.request_model import DELAY_PROBS, T_Z, check_transition_matrix
from cs238.simulator import EDGES, J3, J4, HospitalGraph, RewardConfig, make_scenario, run_episode
from experiments.common import (EPISODE_FIELDS, INFO_AGE_THRESHOLD, RESULTS, SMOKE_SEEDS,
                                TimedPolicy, episode_row, write_csv)

OUT = RESULTS / "sensitivity"
SEEDS = range(1000, 1200)
POLICY_NAMES = ("commitment_v2_full", "never_query", "periodic_3", "info_age_3", "belief_planner")
NOMINAL_LEVELS = {"change_rate": 1, "query_cost": 2, "segment_length": 3, "horizon": 20}
AXES = {
    "change_rate": "Request change-rate multiplier",
    "query_cost": "Query cost",
    "segment_length": "Commitment segment length (steps)",
    "horizon": "Episode horizon (steps)",
}


@dataclass(frozen=True)
class Setting:
    factor: str
    level: float
    graph: HospitalGraph
    transition: np.ndarray
    rewards: RewardConfig
    horizon: int


def scaled_transition(multiplier):
    transition = T_Z * multiplier
    np.fill_diagonal(transition, 0)
    np.fill_diagonal(transition, 1 - transition.sum(axis=1))
    check_transition_matrix(transition)
    return transition


def settings():
    nominal = Setting("", 0, HospitalGraph(), T_Z, RewardConfig(reversal_cost=10), 20)
    for level in (0.5, 1, 2):
        yield replace(nominal, factor="change_rate", level=level, transition=scaled_transition(level))
    for level in (0.5, 2, 5):
        yield replace(nominal, factor="query_cost", level=level,
                      rewards=replace(nominal.rewards, query_cost=level))
    for level in (2, 3, 5):
        edges = {**EDGES, (J3, J4): level}
        graph = HospitalGraph(edges=edges, commit_edge=(J3, J4))
        yield replace(nominal, factor="segment_length", level=level, graph=graph)
    for level in (15, 20, 30):
        yield replace(nominal, factor="horizon", level=level, horizon=level)


def evaluate(setting, seeds):
    planner = BeliefPlanner(DELAY_PROBS, setting.rewards, horizon=setting.horizon, T=setting.transition)
    setup_start = perf_counter_ns()
    exact_value = planner.setup(setting.graph)
    setup_ms = (perf_counter_ns() - setup_start) / 1e6
    policies = [TimedPolicy(policy) for policy in (
        CommitmentPolicyV2(setting.rewards, DELAY_PROBS, horizon=setting.horizon,
                           info_age_threshold=INFO_AGE_THRESHOLD),
        NeverQuery(), PeriodicQuery(3), InfoAgeQuery(3), planner,
    )]
    if tuple(policy.name for policy in policies) != POLICY_NAMES:
        raise RuntimeError("Unexpected policy labels")

    rows = []
    for seed in seeds:
        scenario = make_scenario(seed, setting.horizon, setting.transition, DELAY_PROBS)
        for policy in policies:
            result = run_episode(policy, scenario, setting.graph, setting.rewards, setting.transition)
            rows.append(episode_row("default", 10, seed, result, policy,
                                    factor=setting.factor, level=setting.level))

    means = {
        "mean_reward": "total_reward", "correct_delivery_rate": "success",
        "incorrect_delivery_rate": "incorrect_delivery", "mean_queries": "query_count",
        "mean_reversals": "reversals", "mean_travel_steps": "travel_steps",
        "mean_unnecessary_travel_after_invalid": "unnecessary_travel_after_invalid",
        "mean_decision_ms": "decision_ms",
    }
    summaries = []
    for name in POLICY_NAMES:
        subset = [row for row in rows if row["policy"] == name]
        summary = {"factor": setting.factor, "level": setting.level, "policy": name,
                   "episodes": len(subset)}
        summary.update({key: np.mean([row[field] for row in subset]) for key, field in means.items()})
        summary["exact_expected_reward"] = exact_value if name == planner.name else ""
        summary["planner_setup_ms"] = setup_ms if name == planner.name else ""
        summaries.append(summary)
    print(f"{setting.factor:14} {setting.level:4g} | {len(rows)} rows | "
          f"v2 {summaries[0]['mean_reward']:+.3f}, planner {summaries[-1]['mean_reward']:+.3f}", flush=True)
    return rows, summaries


def validate(rows, all_settings, seeds):
    keys = {(r["factor"], r["level"], r["seed"], r["policy"]) for r in rows}
    expected = {(setting.factor, setting.level, seed, name)
                for setting in all_settings for seed in seeds for name in POLICY_NAMES}
    if keys != expected or len(rows) != len(expected):
        raise RuntimeError("Missing or duplicate sensitivity episode keys")
    fields = tuple(field for field in EPISODE_FIELDS if field != "decision_ms")
    nominal_rows = {factor: [] for factor in AXES}
    for row in rows:
        if row["level"] == NOMINAL_LEVELS[row["factor"]]:
            nominal_rows[row["factor"]].append(tuple(row[field] for field in fields))
    if any(records != nominal_rows["query_cost"] for records in nominal_rows.values()):
        raise RuntimeError("Repeated nominal settings diverged")


def plot(path, summaries):
    figure, panels = plt.subplots(2, 2, figsize=(10, 6.8), sharey=True)
    styles = (
        ("Commitment v2", "#9a4c10", "o"), ("Never query", "#616b77", "x"),
        ("Periodic 3", "#496955", "v"), ("Information age 3", "#715290", "D"),
        ("Exact planner", "#2466a6", "s"),
    )
    for axis, (factor, label) in zip(panels.flat, AXES.items()):
        levels = sorted({s["level"] for s in summaries if s["factor"] == factor})
        for name, (display, color, marker) in zip(POLICY_NAMES, styles):
            series = [s for s in summaries if s["factor"] == factor and s["policy"] == name]
            axis.plot([s["level"] for s in series], [s["mean_reward"] for s in series], label=display,
                      color=color, marker=marker, linewidth=1.6)
        axis.set_xticks(levels, [f"{level:g}" for level in levels])
        axis.set_xlabel(label)
        axis.grid(axis="y", alpha=0.23)
        axis.spines[["top", "right"]].set_visible(False)
    for axis in panels[:, 0]:
        axis.set_ylabel("Mean total reward")
    figure.suptitle("One-factor sensitivity at default delay and reversal cost 10\n"
                    f"{summaries[0]['episodes']} matched seeds per setting", fontsize=15)
    handles, labels = panels[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=len(styles), bbox_to_anchor=(0.5, 0.02))
    figure.tight_layout(rect=(0, 0.075, 1, 0.92))
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Seeds 0-19, written to the smoke/ subfolder.")
    smoke = parser.parse_args().smoke
    seeds = SMOKE_SEEDS if smoke else SEEDS
    out = OUT / "smoke" if smoke else OUT
    all_settings = list(settings())
    rows, summaries = [], []
    for setting in all_settings:
        setting_rows, setting_summaries = evaluate(setting, seeds)
        rows.extend(setting_rows)
        summaries.extend(setting_summaries)
    validate(rows, all_settings, seeds)

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "episodes.csv", rows, EPISODE_FIELDS + ("factor", "level"))
    write_csv(out / "summary.csv", summaries, tuple(summaries[0]))
    plot(out / "sensitivity.png", summaries)
    print(f"Verified {len(rows)} episode rows and repeated nominal settings in {out}", flush=True)


if __name__ == "__main__":
    main()
