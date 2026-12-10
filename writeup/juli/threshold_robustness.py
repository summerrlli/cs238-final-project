"""Does the threshold structure of the optimal query rule hold beyond one map and one parameter set?

    python writeup/juli/threshold_robustness.py [--samples 300] [--part params|graphs|both]

Everything below was fixed before any result was seen.

Classification (identical to query_structure.py, whose functions are imported):
for each position on the shortest SUPPLY->ED route and each decision time t,
with last report ACT and nothing pending, find the report ages at which QUERY
is strictly optimal, and classify the set as never / threshold / band / gaps.

Primary metric: among (position, time) pairs where querying is optimal at some
age, the share whose set is a threshold.

Secondary metric (where thresholds are lowest): for each route position, the
median minimum age a* over the times where the rule is a threshold. A position
is a DECISION POINT if the cheapest next move toward ED and toward ALT differ
(costs include the setting's reversal cost), or if the next move toward ED
enters the commitment edge. We report, per instance, whether the lowest median
a* is attained at a decision point (ties count), whether it is attained only at
decision points (strict), and the chance rate = share of route positions with a
threshold that are decision points.

Part "params": the 7-node map with N random parameter sets drawn from
  T upper-triangular (status only moves forward, as in the paper):
      P(ACT->RED) ~ U(0.02, 0.25), P(ACT->INV) ~ U(0.01, 0.15),
      P(RED->INV) ~ U(0.02, 0.25);
  D_max ~ uniform{0,...,4}, p_D ~ Dirichlet(1,...,1) on {0,...,D_max};
  query cost ~ U(0.5, 5), reversal cost ~ U(0, 30);
  wrong destination ~ U(-100, -20), invalid delivery ~ U(-60, 0),
  abandon valid ~ U(-100, -20), timeout ~ U(-80, -20);
  correct delivery 100, return invalid 0, move and wait cost 1, horizon 20.
  RNG seed 20261209.
Part "graphs": the 30 random scaling graphs (10 each at 20, 50, 100 nodes;
graph ids 0-9) under the paper's 9 main settings.

Writes writeup/juli/threshold_robustness_{params,graphs}.csv (one row per instance).
"""

import argparse
import csv
import statistics as st
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from query_structure import classify, query_ages  # noqa: E402

from cs238.belief_planner import BeliefPlanner, next_hop_to_ed  # noqa: E402
from cs238.simulator import (ALT, COMMIT_EDGE, ED, SUPPLY, TERMINAL_NODES, HospitalGraph,  # noqa: E402
                             Position, RewardConfig)
from experiments.common import DELAY_PROFILES, HORIZON, REVERSAL_COSTS  # noqa: E402
from experiments.scaling.graphs import make_graph  # noqa: E402

SEED = 20261209


def route_to_ed(planner, graph):
    """Non-terminal positions on the robot's shortest route from SUPPLY to ED, in order."""
    pos, route = Position(SUPPLY), []
    while True:
        route.append(pos)
        pos = planner.advance(pos, next_hop_to_ed(graph, planner.advance, pos))[0]
        if pos.at_node and pos.u in TERMINAL_NODES:
            return route


def is_decision_point(graph, pos, rev_cost):
    if pos.at_node and pos.u == SUPPLY:
        return False
    to_ed = graph.next_hop(pos, ED, rev_cost=rev_cost)
    to_alt = graph.next_hop(pos, ALT, rev_cost=rev_cost)
    enters_sigma = pos.at_node and (pos.u, to_ed) == COMMIT_EDGE
    return to_ed != to_alt or enters_sigma


def analyze(planner, graph, rev_cost):
    """Return the metrics for one solved instance."""
    route = route_to_ed(planner, graph)
    kinds, mins = Counter(), {}
    for i, pos in enumerate(route):
        for t in range(i, HORIZON):
            ages = query_ages(planner, t, pos)
            kind = classify(ages, t)
            kinds[kind] += 1
            if kind == "threshold":
                mins.setdefault(pos, []).append(ages[0])
    ever = kinds["threshold"] + kinds["band"] + kinds["gaps"]
    row = {"route_len": len(route), "never": kinds["never"], "threshold": kinds["threshold"],
           "band": kinds["band"], "gaps": kinds["gaps"],
           "threshold_share": kinds["threshold"] / ever if ever else ""}
    med = {p: st.median(v) for p, v in mins.items()}
    if med:
        dec = {p for p in med if is_decision_point(graph, p, rev_cost)}
        low = min(med.values())
        argmin = {p for p, m in med.items() if m == low}
        row.update(lowest_at_decision=int(bool(argmin & dec)),
                   lowest_only_at_decision=int(argmin <= dec),
                   chance=len(dec) / len(med), positions_with_threshold=len(med))
    return row


def random_params(rng):
    a_r, a_i, r_i = rng.uniform(0.02, 0.25), rng.uniform(0.01, 0.15), rng.uniform(0.02, 0.25)
    T = np.array([[1 - a_r - a_i, a_r, a_i], [0, 1 - r_i, r_i], [0, 0, 1]])
    d_max = int(rng.integers(0, 5))
    delay = dict(enumerate(rng.dirichlet(np.ones(d_max + 1))))
    rewards = RewardConfig(query_cost=rng.uniform(0.5, 5), reversal_cost=rng.uniform(0, 30),
                           wrong_destination=rng.uniform(-100, -20),
                           invalid_delivery=rng.uniform(-60, 0),
                           abandon_valid=rng.uniform(-100, -20), timeout=rng.uniform(-80, -20))
    return T, delay, rewards, {"p_act_red": a_r, "p_act_inv": a_i, "p_red_inv": r_i, "d_max": d_max,
                               "delay": " ".join(f"{p:.3f}" for p in delay.values()),
                               "query_cost": rewards.query_cost,
                               "reversal_cost": rewards.reversal_cost,
                               "wrong": rewards.wrong_destination,
                               "invalid": rewards.invalid_delivery,
                               "abandon": rewards.abandon_valid, "timeout": rewards.timeout}


def write(rows, name):
    out = HERE / f"threshold_robustness_{name}.csv"
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")


def summarize(rows, label):
    thr = sum(r["threshold"] for r in rows)
    ever = sum(r["threshold"] + r["band"] + r["gaps"] for r in rows)
    shares = [r["threshold_share"] for r in rows if r["threshold_share"] != ""]
    dec = [r for r in rows if "lowest_at_decision" in r]
    print(f"{label}: {len(rows)} instances; pooled threshold share {thr}/{ever} = {thr / ever:.3f}; "
          f"per-instance median {st.median(shares):.3f}, min {min(shares):.3f}; "
          f"instances with no optimal query {len(rows) - len(shares)}")
    if dec:
        print(f"  lowest a* at a decision point: {np.mean([r['lowest_at_decision'] for r in dec]):.3f} "
              f"(strict {np.mean([r['lowest_only_at_decision'] for r in dec]):.3f}); "
              f"chance {np.mean([r['chance'] for r in dec]):.3f}")


def run_params(n):
    rng, rows, graph = np.random.default_rng(SEED), [], HospitalGraph()
    for i in range(n):
        T, delay, rewards, info = random_params(rng)
        planner = BeliefPlanner(delay, rewards, HORIZON, T=T)
        planner.setup(graph)
        rows.append({"sample": i, **info, **analyze(planner, graph, rewards.reversal_cost)})
    write(rows, "params")
    summarize(rows, "random parameters, 7-node map")


def run_graphs():
    rows = []
    for size in (20, 50, 100):
        for gid in range(10):
            graph = make_graph(size, gid)
            for profile, delay in DELAY_PROFILES.items():
                for cost in REVERSAL_COSTS:
                    planner = BeliefPlanner(delay, RewardConfig(reversal_cost=cost), HORIZON)
                    planner.setup(graph)
                    rows.append({"graph_size": size, "graph_id": gid, "delay_profile": profile,
                                 "reversal_cost": cost, **analyze(planner, graph, cost)})
            print(f"  graph {size}/{gid} done", flush=True)
    write(rows, "graphs")
    summarize(rows, "random graphs, 9 main settings")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=300)
    ap.add_argument("--part", choices=("params", "graphs", "both"), default="both")
    args = ap.parse_args()
    if args.part in ("params", "both"):
        run_params(args.samples)
    if args.part in ("graphs", "both"):
        run_graphs()


if __name__ == "__main__":
    main()
