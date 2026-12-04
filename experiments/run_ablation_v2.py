"""Run the paired v2 ablation with and without information-age fallback."""

import argparse

import numpy as np

from cs238.commitment_policy_v2 import CommitmentPolicyV2
from cs238.request_model import T_Z
from cs238.simulator import HospitalGraph, Position, RewardConfig, format_trace, make_scenario, run_episode
from experiments.common import (DELAY_PROFILES, EPISODE_FIELDS, EVALUATION_SEEDS, HORIZON,
                                INFO_AGE_THRESHOLD, RESULTS, REVERSAL_COSTS, SMOKE_SEEDS,
                                TimedPolicy, bootstrap_draws, episode_row, write_csv)
from experiments.run_ablation import paired_summary, plot_summary

OUT = RESULTS / "ablation_v2"
POLICIES = ("commitment_v2_full", "commitment_v2_no_term")


def record_example(examples, profile, cost, seed, graph, result_full, result_ablated, equation_steps):
    if cost == 0 or profile not in ("immediate", "default") or profile in examples:
        return
    entry, exit_node = graph.commit_edge
    inside = str(Position(entry, exit_node, 1))
    first_entry = next((row["t"] for row in result_full.trace
                        if row["pos_before"] == entry and row["pos_after"] == inside), None)
    for decision in equation_steps:
        reply = next((row for row in result_full.trace
                      if row["t"] >= decision and row["report"]), None)
        if reply is None:
            continue
        reply_time = reply["t"] + 1
        if profile == "immediate" and not reply["report"].startswith(("RED@", "INV@")):
            continue
        if profile == "default" and (first_entry is None or reply_time <= first_entry):
            continue
        examples[profile] = (
            f"{profile}, reversal cost {cost}, seed {seed}\n"
            f"Eq. 2 query at t={decision}, sampled at t={decision + 1}, reply at t={reply_time}, "
            f"first forward entry decision: {first_entry}\n\n"
            f"Full policy ({result_full.outcome}, reward {result_full.total_reward:g})\n"
            f"{format_trace(result_full.trace)}\n\n"
            f"Ablated policy ({result_ablated.outcome}, reward {result_ablated.total_reward:g})\n"
            f"{format_trace(result_ablated.trace)}\n"
        )
        return


def evaluate(scenarios, seeds, fallback):
    graph = HospitalGraph()
    rows, summaries, examples = [], [], {}
    draws = bootstrap_draws(len(seeds))
    for profile, delay_probs in DELAY_PROFILES.items():
        for cost in REVERSAL_COSTS:
            rewards = RewardConfig(reversal_cost=cost)
            full = TimedPolicy(CommitmentPolicyV2(
                rewards, delay_probs, horizon=HORIZON, info_age_threshold=fallback
            ))
            ablated = TimedPolicy(CommitmentPolicyV2(
                rewards, delay_probs, commitment_weight=0, horizon=HORIZON,
                info_age_threshold=fallback,
            ))
            full_rows, ablated_rows = [], []
            eq2_full, eq2_ablated = [], []
            for seed in seeds:
                scenario = scenarios[profile][seed]
                result_full = run_episode(full, scenario, graph, rewards, T_Z)
                result_ablated = run_episode(ablated, scenario, graph, rewards, T_Z)
                if cost == 0 and (result_full.trace != result_ablated.trace or
                                  full.policy.eq2_query_steps != ablated.policy.eq2_query_steps):
                    raise RuntimeError(f"Zero-cost arms diverged for {profile}, seed {seed}")
                full_row = episode_row(profile, cost, seed, result_full, full)
                ablated_row = episode_row(profile, cost, seed, result_ablated, ablated)
                rows.extend((full_row, ablated_row))
                full_rows.append(full_row)
                ablated_rows.append(ablated_row)
                eq2_full.append(full.policy.eq2_query_count)
                eq2_ablated.append(ablated.policy.eq2_query_count)
                record_example(examples, profile, cost, seed, graph, result_full, result_ablated,
                               full.policy.eq2_query_steps)
            summary = paired_summary(profile, cost, full_rows, ablated_rows, draws)
            summary.update({
                "eq2_episodes_full": np.count_nonzero(eq2_full),
                "eq2_episodes_no_term": np.count_nonzero(eq2_ablated),
                "mean_eq2_queries_full": np.mean(eq2_full),
                "mean_eq2_queries_no_term": np.mean(eq2_ablated),
            })
            summaries.append(summary)
            print(f"fallback={str(fallback):4} {profile:9} cost {cost:2} | "
                  f"reward difference {summary['reward_difference']:+.3f} | "
                  f"Eq. 2 episodes {summary['eq2_episodes_full']}/{len(seeds)} "
                  f"and {summary['eq2_episodes_no_term']}/{len(seeds)} | "
                  f"mean queries {summary['queries_full']:.3f} vs {summary['queries_no_term']:.3f}",
                  flush=True)
    return rows, summaries, examples


def save_results(out, seeds, rows, summaries, examples):
    keys = {(r["delay_profile"], r["reversal_cost"], r["seed"], r["policy"]) for r in rows}
    expected = {(profile, cost, seed, policy)
                for profile in DELAY_PROFILES for cost in REVERSAL_COSTS
                for seed in seeds for policy in POLICIES}
    if len(rows) != len(expected) or keys != expected:
        raise RuntimeError("Missing or duplicate episode keys")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "episodes.csv", rows, EPISODE_FIELDS)
    write_csv(out / "paired_summary.csv", summaries, tuple(summaries[0]))
    plot_summary(out / "paired_effects.png", summaries)
    missing = (f"No matching Eq. 2 trace for {profile} in this run.\n"
               for profile in ("immediate", "default") if profile not in examples)
    text = "\n\n".join([*examples.values(), *missing])
    (out / "example_traces.txt").write_text(text, encoding="utf-8")
    print(f"Verified {len(rows)} episode rows in {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Seeds 0-19, written to the smoke/ subfolder.")
    smoke = parser.parse_args().smoke
    seeds = SMOKE_SEEDS if smoke else EVALUATION_SEEDS
    out = OUT / "smoke" if smoke else OUT
    scenarios = {profile: {seed: make_scenario(seed, HORIZON, T_Z, delays) for seed in seeds}
                 for profile, delays in DELAY_PROFILES.items()}
    save_results(out, seeds, *evaluate(scenarios, seeds, fallback=INFO_AGE_THRESHOLD))
    save_results(out / "no_fallback", seeds, *evaluate(scenarios, seeds, fallback=None))


if __name__ == "__main__":
    main()
