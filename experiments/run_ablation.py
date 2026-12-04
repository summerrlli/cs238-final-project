"""Run the paired commitment-term ablation and save reproducible results."""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cs238.commitment_policy import CommitmentPolicy
from cs238.request_model import T_Z
from cs238.simulator import QUERY, HospitalGraph, Position, RewardConfig, format_trace
from cs238.simulator import make_scenario, run_episode
from experiments.common import (DELAY_PROFILES, EPISODE_FIELDS, EVALUATION_SEEDS, HORIZON,
                                INFO_AGE_THRESHOLD, RESULTS, REVERSAL_COSTS, SMOKE_SEEDS,
                                TimedPolicy, bootstrap_draws, episode_row, write_csv)

# Both arms keep the info-age fallback, so this tests the commitment term on top of it.
# The Eq.-2-only results (no fallback) are kept at commit 3042839.
OUT = RESULTS / "ablation"


def record_examples(examples, profile, cost, seed, full, ablated, graph):
    if (profile, cost) not in (("immediate", 10), ("default", 20)) or profile in examples:
        return
    query_index = next((i for i, row in enumerate(full.trace) if row["action"] == QUERY), None)
    if query_index is None:
        return
    reply_index = next((i for i in range(query_index, len(full.trace)) if full.trace[i]["report"]), None)
    if reply_index is None:
        return
    entry, exit_node = graph.commit_edge
    first_transit = str(Position(entry, exit_node, 1))
    enter_index = next((i for i, row in enumerate(full.trace)
                        if row["pos_before"] == entry and row["pos_after"] == first_transit), None)
    report = full.trace[reply_index]["report"]
    if profile == "immediate" and (reply_index != query_index or not report.startswith(("RED@", "INV@"))):
        return
    if profile == "default" and (enter_index is None or reply_index < enter_index):
        return
    query_time = full.trace[query_index]["t"]
    reply_time = full.trace[reply_index]["t"] + 1
    examples[profile] = (
        f"Delay profile: {profile}; reversal cost: {cost}; seed: {seed}\n"
        f"Query at decision {query_time}; sample at {query_time + 1}; reply at {reply_time}; "
        f"realized delay {reply_time - (query_time + 1)}\n"
        f"First forward entry decision: "
        f"{full.trace[enter_index]['t'] if enter_index is not None else 'none'}\n\n"
        f"Full policy, {full.outcome}, reward {full.total_reward:g}\n{format_trace(full.trace)}\n\n"
        f"Ablated policy, {ablated.outcome}, reward {ablated.total_reward:g}\n"
        f"{format_trace(ablated.trace)}\n"
    )


def paired_summary(profile, cost, full, ablated, draws):
    reward_full = np.array([row["total_reward"] for row in full])
    reward_ablated = np.array([row["total_reward"] for row in ablated])
    differences = reward_full - reward_ablated
    low, high = np.quantile(differences[draws].mean(axis=1), (0.025, 0.975))
    reversals_full = np.mean([row["reversals"] for row in full])
    reversals_ablated = np.mean([row["reversals"] for row in ablated])
    return {
        "delay_profile": profile, "reversal_cost": cost, "paired_seeds": len(full),
        "mean_reward_full": reward_full.mean(), "mean_reward_no_term": reward_ablated.mean(),
        "reward_difference": differences.mean(), "reward_ci_low": low, "reward_ci_high": high,
        "reversals_full": reversals_full, "reversals_no_term": reversals_ablated,
        "reversal_difference": reversals_full - reversals_ablated,
        "queries_full": np.mean([row["query_count"] for row in full]),
        "queries_no_term": np.mean([row["query_count"] for row in ablated]),
        "correct_delivery_rate_full": np.mean([row["success"] for row in full]),
        "correct_delivery_rate_no_term": np.mean([row["success"] for row in ablated]),
    }


def evaluate(seeds):
    graph = HospitalGraph()
    rows, summaries, examples = [], [], {}
    draws = bootstrap_draws(len(seeds))  # same ordered seeds in every cell
    for profile, delay_probs in DELAY_PROFILES.items():
        scenarios = {seed: make_scenario(seed, HORIZON, T_Z, delay_probs) for seed in seeds}
        for cost in REVERSAL_COSTS:
            rewards = RewardConfig(reversal_cost=cost)
            full = TimedPolicy(CommitmentPolicy(
                rewards, delay_probs, horizon=HORIZON, info_age_threshold=INFO_AGE_THRESHOLD
            ))
            ablated = TimedPolicy(CommitmentPolicy(
                rewards, delay_probs, commitment_weight=0, horizon=HORIZON,
                info_age_threshold=INFO_AGE_THRESHOLD,
            ))
            full_rows, ablated_rows = [], []
            for seed, scenario in scenarios.items():
                result_full = run_episode(full, scenario, graph=graph, rewards=rewards, T=T_Z)
                result_ablated = run_episode(ablated, scenario, graph=graph, rewards=rewards, T=T_Z)
                if cost == 0 and result_full.trace != result_ablated.trace:
                    raise RuntimeError(f"Zero-cost control diverged in {profile}, seed {seed}")
                full_row = episode_row(profile, cost, seed, result_full, full)
                ablated_row = episode_row(profile, cost, seed, result_ablated, ablated)
                rows.extend((full_row, ablated_row))
                full_rows.append(full_row)
                ablated_rows.append(ablated_row)
                record_examples(examples, profile, cost, seed, result_full, result_ablated, graph)
            summary = paired_summary(profile, cost, full_rows, ablated_rows, draws)
            summaries.append(summary)
            print(f"{profile:9} cost {cost:2} | {len(seeds)} pairs | "
                  f"reward difference {summary['reward_difference']:+.3f}", flush=True)
    return rows, summaries, examples


def plot_summary(path, summaries):
    figure, (reward_axis, reversal_axis) = plt.subplots(
        1, 2, figsize=(10.4, 5.5), sharey=True, layout="constrained"
    )
    positions = np.arange(len(summaries))
    profile_names = {"immediate": "Immediate", "default": "Default", "fixed_3": "Fixed 3 steps"}
    labels = [f"{profile_names[row['delay_profile']]}   ·   cost {row['reversal_cost']}"
              for row in summaries]
    colors = [{"immediate": "#2466a6", "default": "#9a4c10", "fixed_3": "#496955"}[row["delay_profile"]]
              for row in summaries]
    for axis in (reward_axis, reversal_axis):
        axis.axvline(0, color="#63707e", linewidth=1, linestyle="--", zorder=1)
        axis.grid(axis="x", alpha=0.22)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
        axis.set_axisbelow(True)
    reward_axis.hlines(positions, [row["reward_ci_low"] for row in summaries],
                       [row["reward_ci_high"] for row in summaries], color=colors, linewidth=2)
    reward_axis.scatter([row["reward_difference"] for row in summaries], positions, c=colors, zorder=3)
    reversal_axis.scatter([row["reversal_difference"] for row in summaries], positions, c=colors, zorder=3)
    reward_axis.set_yticks(positions, labels)
    reward_axis.invert_yaxis()
    reward_axis.set_xlabel("Mean reward difference (95% paired bootstrap interval)", fontsize=10)
    reversal_axis.set_xlabel("Mean reversal count difference", fontsize=10)
    figure.suptitle("Effect of the commitment term\n"
                    f"Full policy minus ablated policy · {summaries[0]['paired_seeds']} paired seeds per setting",
                    fontsize=15)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Seeds 0-19, written to the smoke/ subfolder.")
    smoke = parser.parse_args().smoke
    seeds = SMOKE_SEEDS if smoke else EVALUATION_SEEDS
    out = OUT / "smoke" if smoke else OUT
    rows, summaries, examples = evaluate(seeds)
    actual_keys = {(r["delay_profile"], r["reversal_cost"], r["seed"], r["policy"]) for r in rows}
    expected_keys = {(profile, cost, seed, policy)
                     for profile in DELAY_PROFILES for cost in REVERSAL_COSTS for seed in seeds
                     for policy in ("commitment_full", "commitment_no_term")}
    if actual_keys != expected_keys or len(rows) != len(expected_keys):
        raise RuntimeError("Missing or duplicate episode keys")
    if set(examples) != {"immediate", "default"}:
        raise RuntimeError("The run did not produce both an immediate and a late trace")

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "episodes.csv", rows, EPISODE_FIELDS)
    write_csv(out / "paired_summary.csv", summaries, tuple(summaries[0]))
    plot_summary(out / "paired_effects.png", summaries)
    (out / "example_traces.txt").write_text("\n\n".join(examples.values()), encoding="utf-8")
    print(f"Verified {len(rows)} episode rows and wrote results to {out}")


if __name__ == "__main__":
    main()
