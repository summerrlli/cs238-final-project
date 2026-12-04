"""General-purpose POMDP solvers (SARSOP, POMCP, DESPOT) on the scaling graphs.

Usage:
    python -m experiments.scaling.solvers --solver sarsop --budget 60 --sarsop-bin PATH/pomdpsol
    python -m experiments.scaling.solvers --solver pomcp --budget 1000
    python -m experiments.scaling.solvers --solver despot --budget 100
    python -m experiments.scaling.solvers --summary          # rebuild summary.csv from saved runs
    add --smoke for 20-node graphs 0-1, seeds 0-19 (as scaling.run --smoke; writes
    results/scaling/solvers/smoke/)

Same setting as scaling/run.py: default delay, reversal cost 10, horizon 20,
20/50/100-node graphs 0-9 and seeds 1000-1199. Each seed has the same
scenario, so every episode pairs with the exact planner's episode in
results/scaling/episodes.csv.

SARSOP gets `budget` seconds per graph. It solves once per graph, serially on
an otherwise idle machine, so its times are clean.
POMCP gets `budget` simulations and DESPOT `budget` explorations per decision.
Both use the setting tuned on the 7-node map (results/pomcp/tuning_*.csv,
results/despot/tuning_*.csv) and are not re-tuned per graph. They run in 8
worker processes, so their decision times are approximate.

The SARSOP export labels moves by neighbour index (move_labels="neighbors").
One MOVE action per node would give ~100 actions. We also record the exact
planner's value with the same discount (DISCOUNT in run_sarsop.py).
SARSOP's bounds must bracket it.

Writes results/scaling/solvers/:
    <solver>_<budget>_episodes.csv   EPISODE_FIELDS + graph_size, graph_id
    sarsop_<budget>_bounds.csv       per graph: states, actions, solve time,
                                     bounds, exact discounted value, alphas
    summary.csv                      per (graph_size, policy): reward with 95%
                                     CI, and the paired gap to the exact planner
                                     with a 95% bootstrap CI over episodes
"""

import argparse
import csv
import subprocess
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from cs238.belief_planner import BeliefPlanner
from cs238.despot import DESPOTPolicy
from cs238.pomcp import POMCPPolicy
from cs238.request_model import DELAY_PROBS, T_Z
from cs238.sarsop_baseline import FlatModel, SARSOPPolicy, load_policy, parse_bounds
from cs238.simulator import RewardConfig, make_scenario, run_episode
from experiments import run_despot, run_pomcp
from experiments.checkpoint import run_resumable
from experiments.common import (BOOTSTRAP_DRAWS, EPISODE_FIELDS, HORIZON, SMOKE_SEEDS, TimedPolicy,
                                episode_row, mean_ci, write_csv)
from experiments.run_sarsop import DISCOUNT
from experiments.scaling.graphs import make_graph
from experiments.scaling.run import (DELAY_PROFILE, GRAPHS_PER_SIZE, OUT as SCALING_OUT,
                                     REVERSAL_COST, SEEDS, SIZES, SMOKE_GRAPHS, SMOKE_SIZES)

OUT = SCALING_OUT / "solvers"
FIELDS = EPISODE_FIELDS + ("graph_size", "graph_id")
WORKERS = 8
GAP_BOOTSTRAP_SEED = 20261203


@lru_cache(maxsize=None)
def get_graph(size, gid):
    return make_graph(size, gid)


@lru_cache(maxsize=None)
def get_scenario(seed):
    return make_scenario(seed, HORIZON, T_Z, DELAY_PROBS)


def run_online(job):
    """One POMCP or DESPOT episode (worker process)."""
    solver, size, gid, seed, budget, setting = job
    graph, rewards = get_graph(size, gid), RewardConfig(reversal_cost=REVERSAL_COST)
    if solver == "pomcp":
        c, rollout = setting
        policy = POMCPPolicy(DELAY_PROBS, rewards, HORIZON, n_sims=budget, c=c, rollout=rollout,
                             seed=seed)
    else:
        lam, default = setting
        policy = DESPOTPolicy(DELAY_PROBS, rewards, HORIZON, K=run_despot.K, max_trials=budget,
                              lam=lam, xi=run_despot.XI, default=default, seed=seed)
    policy.setup(graph)
    timed = TimedPolicy(policy)
    r = run_episode(timed, get_scenario(seed), graph, rewards)
    return episode_row(DELAY_PROFILE, REVERSAL_COST, seed, r, timed, graph_size=size, graph_id=gid,
                       setting=list(setting))


def online_setting(solver, budget):
    """The (c, rollout) or (lambda, default) tuned on the 7-node map for this budget."""
    return {"pomcp": run_pomcp, "despot": run_despot}[solver].chosen_setting(budget)


def solve_sarsop_graphs(bin_path, budget, cells, seeds):
    rewards = RewardConfig(reversal_cost=REVERSAL_COST)
    rows, bounds = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for size, gid in cells:
            graph = get_graph(size, gid)
            t0 = time.perf_counter()
            model = FlatModel(graph, DELAY_PROBS, rewards, HORIZON, move_labels="neighbors")
            pomdp, pol, log = (Path(tmp) / f"g.{ext}" for ext in ("pomdp", "policy", "log"))
            model.write_pomdp(pomdp, discount=DISCOUNT)
            export_s = time.perf_counter() - t0
            with open(log, "w") as f:
                subprocess.run([bin_path, str(pomdp), "--timeout", str(budget), "-o", str(pol)],
                               stdout=f, stderr=subprocess.STDOUT, check=True)
            solve_s, lo, hi = parse_bounds(log.read_text())
            exact = BeliefPlanner(DELAY_PROBS, rewards, HORIZON, discount=DISCOUNT).setup(graph)
            policy = TimedPolicy(SARSOPPolicy(model, pol, name=f"sarsop_{budget}s"))
            bounds.append({"graph_size": size, "graph_id": gid, "states": len(model.states),
                           "actions": len(model.actions), "export_s": export_s,
                           "solver_time_s": solve_s, "lower_bound": lo, "upper_bound": hi,
                           "exact_discounted_value": exact,
                           "alpha_vectors": len(load_policy(pol)[0])})
            for seed in seeds:
                r = run_episode(policy, get_scenario(seed), graph, rewards)
                rows.append(episode_row(DELAY_PROFILE, REVERSAL_COST, seed, r, policy,
                                        graph_size=size, graph_id=gid))
            print(f"size {size} graph {gid}: {len(model.states)} states, bounds [{lo:.2f}, "
                  f"{hi:.2f}] exact {exact:.2f}, {solve_s:.0f}s", flush=True)
    return rows, bounds


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def summarize(out, planner_episodes):
    """Per (graph_size, policy) reward and paired gap to the exact planner."""
    planner = {(r["graph_size"], r["graph_id"], r["seed"]): float(r["total_reward"])
               for r in read_csv(planner_episodes) if r["policy"] == "belief_planner"}
    rows = [r for path in sorted(out.glob("*_episodes.csv")) for r in read_csv(path)]
    rng = np.random.default_rng(GAP_BOOTSTRAP_SEED)
    summary = []
    for size, name in sorted({(int(r["graph_size"]), r["policy"]) for r in rows}):
        sel = [r for r in rows if int(r["graph_size"]) == size and r["policy"] == name]
        reward = np.array([float(r["total_reward"]) for r in sel])
        base = np.array([planner[(r["graph_size"], r["graph_id"], r["seed"])] for r in sel])
        diff = reward - base
        draws = rng.integers(len(diff), size=(BOOTSTRAP_DRAWS, len(diff)))
        lo, hi = np.quantile(diff[draws].mean(axis=1), (0.025, 0.975))
        mean, ci_low, ci_high = mean_ci(reward)
        summary.append({
            "graph_size": size, "policy": name, "episodes": len(sel),
            "graphs": len({r["graph_id"] for r in sel}), "mean_reward": mean,
            "reward_ci_low": ci_low, "reward_ci_high": ci_high,
            "planner_mean_reward": base.mean(), "gap_to_planner": diff.mean(),
            "gap_ci_low": lo, "gap_ci_high": hi,
            "correct_delivery_rate": np.mean([float(r["success"]) for r in sel]),
            "queries": np.mean([float(r["query_count"]) for r in sel]),
            "decision_ms_per_episode": np.mean([float(r["decision_ms"]) for r in sel]),
        })
    write_csv(out / "summary.csv", summary)
    for r in summary:
        print(f"{r['graph_size']:3d} {r['policy']:22s} {r['mean_reward']:7.2f}  gap "
              f"{r['gap_to_planner']:6.2f} [{r['gap_ci_low']:.2f}, {r['gap_ci_high']:.2f}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--solver", choices=("sarsop", "pomcp", "despot"))
    parser.add_argument("--budget", type=int, help="SARSOP seconds, POMCP simulations or DESPOT explorations.")
    parser.add_argument("--sarsop-bin", help="Path to the pomdpsol binary.")
    parser.add_argument("--smoke", action="store_true", help="20-node graphs 0-1, seeds 0-19.")
    parser.add_argument("--summary", action="store_true", help="Rebuild summary.csv from saved runs.")
    args = parser.parse_args()
    out, scaling_out = (OUT / "smoke", SCALING_OUT / "smoke") if args.smoke else (OUT, SCALING_OUT)
    out.mkdir(parents=True, exist_ok=True)
    if args.summary:
        summarize(out, scaling_out / "episodes.csv")
        return
    if not args.solver or not args.budget:
        parser.error("--solver and --budget are required")
    if args.smoke:
        sizes, n_graphs, seeds = SMOKE_SIZES, SMOKE_GRAPHS, SMOKE_SEEDS
    else:
        sizes, n_graphs, seeds = SIZES, GRAPHS_PER_SIZE, SEEDS
    cells = [(size, gid) for size in sizes for gid in range(n_graphs)]
    tag = f"{args.solver}_{args.budget}"
    if args.solver == "sarsop":
        if not args.sarsop_bin:
            parser.error("--sarsop-bin is required for sarsop")
        rows, bounds = solve_sarsop_graphs(args.sarsop_bin, args.budget, cells, seeds)
        write_csv(out / f"{tag}_bounds.csv", bounds)
    else:
        setting = online_setting(args.solver, args.budget)
        jobs = [(args.solver, size, gid, seed, args.budget, setting)
                for size, gid in cells for seed in seeds]
        # Saved row by row and keyed on the tuned setting too. Rerunning resumes (checkpoint.py).
        rows = run_resumable(run_online, jobs, job_key=lambda j: (j[1], j[2], j[3], *j[5]),
                             row_key=lambda r: (r["graph_size"], r["graph_id"], r["seed"], *r.get("setting", ())),
                             path=out / f"{tag}_partial.jsonl", workers=WORKERS)
    keys = [(r["graph_size"], r["graph_id"], r["seed"], r["policy"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("duplicate episode keys")
    write_csv(out / f"{tag}_episodes.csv", rows, FIELDS, extrasaction="ignore")
    print(f"done: {len(rows)} unique rows -> {tag}_episodes.csv")


if __name__ == "__main__":
    main()
