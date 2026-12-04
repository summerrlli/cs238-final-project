"""Scaling study: planner cost and policy reward on random hospital graphs.

Usage:
    python -m experiments.scaling.run --smoke   # 20-node graphs 0-1, seeds 0-19
    python -m experiments.scaling.run           # 20/50/100 nodes x 10 graphs x seeds 1000-1199
    python -m experiments.scaling.run --summary-only   # rebuild summary.csv from saved CSVs

Setting: default delay, reversal cost 10, horizon 20, T_Z.
Every policy sees the same scenario for a given seed, on every graph.
Outputs go to results/scaling/ (smoke/ for --smoke). They are rewritten after
every graph, so a partial run survives:
    episodes.csv   EPISODE_FIELDS + graph_size, graph_id
    graphs.csv     per graph: size, positions, state bound, planner states,
                   setup time, peak memory, status (ok / setup_timeout)
    summary.csv    per (graph_size, policy): setup timeouts, reward with 95%
                   CI, delivery rates, queries, decision time. A policy that
                   timed out on every graph still gets a row (episodes = 0).
never_query, periodic, info_age and commitment rerun the simulator's
Bellman-Ford route code at every step. So their decision_ms grows with graph
size for reasons unrelated to planning.
"""

import argparse
import csv
import signal
import tracemalloc
from time import perf_counter_ns

import numpy as np

from cs238.belief_planner import BeliefPlanner, num_positions, state_bound
from cs238.commitment_policy import CommitmentPolicy
from cs238.policies import InfoAgeQuery, NeverQuery, PeriodicQuery
from cs238.pomdp_baselines import QMDPPolicy, VOIMyopicPolicy
from cs238.request_model import DELAY_PROBS, T_Z
from cs238.simulator import RewardConfig, make_scenario, run_episode
from experiments.common import (EPISODE_FIELDS, HORIZON, INFO_AGE_THRESHOLD, RESULTS, SMOKE_SEEDS,
                                TimedPolicy, episode_row, mean_ci, write_csv)
from experiments.scaling.graphs import make_graph

OUT = RESULTS / "scaling"
REVERSAL_COST, DELAY_PROFILE = 10, "default"
SIZES, GRAPHS_PER_SIZE, SEEDS = (20, 50, 100), 10, range(1000, 1200)
SMOKE_SIZES, SMOKE_GRAPHS = (20,), 2
SETUP_LIMIT_S = 600
POLICY_NAMES = ("belief_planner", "qmdp", "voi_myopic", "never_query", "periodic_3",
                "info_age_3", "commitment_full")  # same order as make_policies(), checked in tests


class SetupTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise SetupTimeout()


def timed_setup(policy, graph, track_memory=False):
    """Build a policy's value table under the time limit.

    Returns (setup_ms, peak_mb or None). Raises SetupTimeout."""
    if track_memory:
        tracemalloc.start()
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(SETUP_LIMIT_S)
    start = perf_counter_ns()
    try:
        policy.setup(graph)
    finally:
        signal.alarm(0)
        peak = tracemalloc.get_traced_memory()[1] / 1e6 if track_memory else None
        if track_memory:
            tracemalloc.stop()
    return (perf_counter_ns() - start) / 1e6, peak


def make_policies(rewards):
    return [
        BeliefPlanner(DELAY_PROBS, rewards, HORIZON, T_Z),
        QMDPPolicy(DELAY_PROBS, rewards, HORIZON, T_Z),
        VOIMyopicPolicy(DELAY_PROBS, rewards, HORIZON, T_Z),
        NeverQuery(), PeriodicQuery(3), InfoAgeQuery(INFO_AGE_THRESHOLD),
        CommitmentPolicy(rewards, DELAY_PROBS, horizon=HORIZON, info_age_threshold=INFO_AGE_THRESHOLD),
    ]


def run_graph(size, gid, seeds, scenarios):
    graph = make_graph(size, gid)
    rewards = RewardConfig(reversal_cost=REVERSAL_COST)
    info = {"graph_size": size, "graph_id": gid, "nodes": len(graph.adj),
            "edges": len(graph.length) // 2,  # length stores both directions
            "positions": num_positions(graph),
            "state_bound": state_bound(graph, HORIZON, DELAY_PROBS)}
    rows, timeouts = [], []
    for policy in make_policies(rewards):
        if hasattr(policy, "setup"):
            try:
                ms, _ = timed_setup(policy, graph)
            except SetupTimeout:
                timeouts.append(policy.name)  # logged in graphs.csv, never dropped silently
                continue
            info[f"{policy.name}_setup_ms"] = ms
            if policy.name == "belief_planner":
                info["planner_states"] = policy.cache_size()
                # tracemalloc slows setup ~10x, so memory gets its own untimed pass.
                info["planner_peak_mb"] = timed_setup(
                    BeliefPlanner(DELAY_PROBS, rewards, HORIZON, T_Z), graph, track_memory=True)[1]
        timed, total_ns = TimedPolicy(policy), 0
        for seed in seeds:
            r = run_episode(timed, scenarios[seed], graph, rewards)
            rows.append(episode_row(DELAY_PROFILE, REVERSAL_COST, seed, r, timed,
                                    graph_size=size, graph_id=gid))
            total_ns += timed.decision_ns
        # Setup plus every decision: the fair cost for lazily built tables.
        info[f"{policy.name}_total_ms"] = info.get(f"{policy.name}_setup_ms", 0.0) + total_ns / 1e6
    info["status"] = ";".join(f"setup_timeout:{name}" for name in timeouts) or "ok"
    return rows, info


def summarize(rows, graphs):
    """One row per (graph_size, policy), even if setup timed out on every graph.

    setup_timeouts counts the graphs where that policy's setup timed out."""
    out = []
    for size in sorted({int(g["graph_size"]) for g in graphs}):
        for name in POLICY_NAMES:
            timeouts = sum(f"setup_timeout:{name}" in g["status"].split(";")
                           for g in graphs if int(g["graph_size"]) == size)
            sel = [r for r in rows if int(r["graph_size"]) == size and r["policy"] == name]
            if not sel:
                out.append({"graph_size": size, "policy": name, "episodes": 0, "graphs": 0,
                            "setup_timeouts": timeouts})
                continue
            mean, low, high = mean_ci([float(r["total_reward"]) for r in sel])
            out.append({
                "graph_size": size, "policy": name, "episodes": len(sel),
                "graphs": len({r["graph_id"] for r in sel}), "setup_timeouts": timeouts,
                "mean_reward": mean, "reward_ci_low": low, "reward_ci_high": high,
                "correct_delivery_rate": np.mean([float(r["success"]) for r in sel]),
                "incorrect_delivery_rate": np.mean([float(r["incorrect_delivery"]) for r in sel]),
                "queries": np.mean([float(r["query_count"]) for r in sel]),
                "reversals": np.mean([float(r["reversals"]) for r in sel]),
                "decision_ms_per_episode": np.mean([float(r["decision_ms"]) for r in sel]),
            })
    return out


SUMMARY_FIELDS = ["graph_size", "policy", "episodes", "graphs", "setup_timeouts", "mean_reward",
                  "reward_ci_low", "reward_ci_high", "correct_delivery_rate",
                  "incorrect_delivery_rate", "queries", "reversals", "decision_ms_per_episode"]


GRAPH_FIELDS = ["graph_size", "graph_id", "nodes", "edges", "positions", "state_bound",
                "planner_states", "planner_peak_mb",
                *(f"{name}_setup_ms" for name in POLICY_NAMES[:3]),
                *(f"{name}_total_ms" for name in POLICY_NAMES), "status"]


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true", help="20-node graphs 0-1, seeds 0-19.")
    parser.add_argument("--summary-only", action="store_true",
                        help="rebuild summary.csv from the saved episodes and graphs CSVs")
    args = parser.parse_args()
    if args.smoke:
        sizes, n_graphs, seeds, out = SMOKE_SIZES, SMOKE_GRAPHS, SMOKE_SEEDS, OUT / "smoke"
    else:
        sizes, n_graphs, seeds, out = SIZES, GRAPHS_PER_SIZE, SEEDS, OUT
    if args.summary_only:
        rows, graphs = read_csv(out / "episodes.csv"), read_csv(out / "graphs.csv")
        write_csv(out / "summary.csv", summarize(rows, graphs), SUMMARY_FIELDS)
        print(f"rebuilt {out / 'summary.csv'} from {len(rows)} rows, {len(graphs)} graphs")
        return
    out.mkdir(parents=True, exist_ok=True)
    scenarios = {s: make_scenario(s, HORIZON, T_Z, DELAY_PROBS) for s in seeds}
    rows, graphs = [], []

    for size in sizes:
        for gid in range(n_graphs):
            g_rows, info = run_graph(size, gid, seeds, scenarios)
            rows += g_rows
            graphs.append(info)
            write_csv(out / "episodes.csv", rows, EPISODE_FIELDS + ("graph_size", "graph_id"))
            write_csv(out / "graphs.csv", graphs, GRAPH_FIELDS)
            write_csv(out / "summary.csv", summarize(rows, graphs), SUMMARY_FIELDS)
            print(f"size {size} graph {gid}: P={info['positions']} states={info.get('planner_states')} "
                  f"setup={info.get('belief_planner_setup_ms', float('nan')) / 1000:.1f}s "
                  f"status={info['status']} rows={len(rows)}", flush=True)
    keys = [(r["graph_size"], r["graph_id"], r["seed"], r["policy"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("duplicate episode keys")
    print(f"done: {len(rows)} unique rows, {len(graphs)} graphs")


if __name__ == "__main__":
    main()
