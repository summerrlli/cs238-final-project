"""How do the exact planner and SARSOP (mixed-observability model) compare as the map grows?

    python writeup/juli/momdp_scaling.py --sarsop-bin PATH/pomdpsol [--smoke]

Design, fixed before any result was seen.

Instances: the 30 random graphs of the scaling study (10 each at 20, 50 and
100 nodes; graph ids 0-9), default delay, reversal cost 10, horizon 20, the
same as the paper's scaling runs. For each graph:
  SARSOP: the POMDP written as a MOMDP exactly as in momdp_sarsop.py
    (X = (t, position) observed, Y = (z, pending) hidden; rows written only
    for reachable flat states, the variant checked to give identical bounds),
    discount 0.9999, 60 s limit, single-threaded, one graph at a time.
    Recorded: export time, file size, solver-reported time, first logged time
    with lower bound within 0.01 of the exact discounted value, wall time,
    peak resident memory of pomdpsol (/usr/bin/time -l), bounds (must contain
    the exact discounted value), policy size, alpha vectors, and episodes on
    seeds 1000-1199 compared with the planner's committed episodes
    (results/scaling/episodes.csv): count of equal rewards, mean gap.
  Planner: setup time and peak memory as committed in results/scaling/
    graphs.csv (same graphs; not re-timed here).
Reported per size: median and range of each quantity; the paper's single
50-node pilot (graph 50/0) is one of the 30 and must reproduce.
Large model and policy files are deleted after each graph.

Writes writeup/juli/momdp_scaling/{graphs.csv, run.log}.
"""

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from momdp_sarsop import MomdpModel, MomdpPolicy, progress, time_to  # noqa: E402

from cs238.belief_planner import BeliefPlanner  # noqa: E402
from cs238.request_model import DELAY_PROBS  # noqa: E402
from cs238.sarsop_baseline import FlatModel  # noqa: E402
from cs238.simulator import RewardConfig, run_episode  # noqa: E402
from experiments.common import HORIZON  # noqa: E402
from experiments.run_sarsop import DISCOUNT  # noqa: E402
from experiments.scaling.run import OUT as SCALING_OUT, REVERSAL_COST, SEEDS  # noqa: E402
from experiments.scaling.solvers import get_graph, get_scenario  # noqa: E402

OUT = HERE / "momdp_scaling"
SIZES, GRAPHS = (20, 50, 100), range(10)
LIMIT = 60


def solve_timed(bin_path, model_path, policy_path):
    """Run pomdpsol under /usr/bin/time -l; return (wall_s, progress rows, peak RSS bytes)."""
    log = policy_path.with_suffix(".log")
    t0 = perf_counter()
    with open(log, "w") as f:
        subprocess.run(["/usr/bin/time", "-l", bin_path, str(model_path), "--timeout", str(LIMIT),
                        "-o", str(policy_path)], stdout=f, stderr=subprocess.STDOUT, check=True)
    wall = perf_counter() - t0
    text = log.read_text()
    rss = int(re.search(r"(\d+)\s+maximum resident set size", text).group(1))
    return wall, progress(text), rss


def run_graph(bin_path, size, gid, planner_rows, exact_eps):
    rewards, graph = RewardConfig(reversal_cost=REVERSAL_COST), get_graph(size, gid)
    t0 = perf_counter()
    flat = FlatModel(graph, DELAY_PROBS, rewards, HORIZON, move_labels="neighbors")
    mom = MomdpModel(flat, reachable_only=True)
    path = OUT / f"g{size}_{gid}.pomdpx"
    mom.write_pomdpx(path)
    export_s = perf_counter() - t0
    pol = OUT / f"g{size}_{gid}.policy"
    wall, rows, rss = solve_timed(bin_path, path, pol)
    t, lo, hi = rows[-1]
    disc = BeliefPlanner(DELAY_PROBS, rewards, HORIZON, discount=DISCOUNT).setup(graph)
    assert lo - 1e-3 <= disc <= hi + 1e-3, (size, gid, lo, disc, hi)
    policy = MomdpPolicy(mom, pol, name="sarsop_momdp_60s")
    gaps = np.array([run_episode(policy, get_scenario(s), graph, rewards).total_reward
                     - exact_eps[(size, gid, s)] for s in SEEDS])
    pr = planner_rows[(size, gid)]
    row = {"graph_size": size, "graph_id": gid, "positions": int(pr["positions"]),
           "flat_states": len(flat.states), "x_values": len(mom.X), "y_values": len(mom.Y),
           "export_s": round(export_s, 2), "pomdpx_bytes": path.stat().st_size,
           "solver_reported_s": t, "time_to_optimal_lb_s": time_to(rows, disc),
           "sarsop_wall_s": round(wall, 2), "sarsop_peak_rss_bytes": rss,
           "lower_bound": lo, "upper_bound": hi, "exact_discounted_value": disc,
           "policy_bytes": pol.stat().st_size, "alpha_vectors": policy.count,
           "episodes": len(gaps), "equal_episode_rewards": int(np.sum(np.abs(gaps) < 1e-9)),
           "mean_gap": float(gaps.mean()),
           "planner_setup_s": float(pr["belief_planner_setup_ms"]) / 1000,
           "planner_peak_mb": float(pr["planner_peak_mb"])}
    path.unlink()
    pol.unlink()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sarsop-bin", required=True)
    ap.add_argument("--smoke", action="store_true", help="graph 20/0 only")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    planner_rows = {(int(r["graph_size"]), int(r["graph_id"])): r
                    for r in csv.DictReader(open(SCALING_OUT / "graphs.csv"))}
    exact_eps = {}
    for r in csv.DictReader(open(SCALING_OUT / "episodes.csv")):
        if r["policy"] == "belief_planner":
            exact_eps[(int(r["graph_size"]), int(r["graph_id"]), int(r["seed"]))] = float(r["total_reward"])
    jobs = [(20, 0)] if args.smoke else [(s, g) for s in SIZES for g in GRAPHS]
    out = OUT / ("smoke.csv" if args.smoke else "graphs.csv")
    done = {}
    if out.exists():
        done = {(int(r["graph_size"]), int(r["graph_id"])): r for r in csv.DictReader(open(out))}
    rows = []
    for size, gid in jobs:
        if (size, gid) in done:
            rows.append(done[(size, gid)])
            continue
        row = run_graph(args.sarsop_bin, size, gid, planner_rows, exact_eps)
        rows.append(row)
        print({k: row[k] for k in ("graph_size", "graph_id", "flat_states", "solver_reported_s",
                                   "sarsop_wall_s", "sarsop_peak_rss_bytes", "equal_episode_rewards",
                                   "planner_setup_s", "planner_peak_mb")}, flush=True)
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(out, "w", newline="") as f:  # rewritten after every graph (resumable)
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
