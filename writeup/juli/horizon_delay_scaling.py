"""E11: how the exact planner's cost grows with the horizon H and the maximum delay D_max.

Run from the repo root: python writeup/juli/horizon_delay_scaling.py

Design (fixed before any run, 2026-12-11):
  * The 7-node hospital map, c_rev = 10, all other parameters as in the main grid.
  * H in {20, 30, 40, 60, 80}.
  * Delay laws: uniform on {0, ..., D_max} and fixed D = D_max, for D_max in {3, 6, 9};
    plus the paper's default law (D_max = 3) as an anchor that must reproduce the
    committed number of states at H = 20 (results/planner/setup_times.csv).
  * Per cell: states visited (memo table size), the Corollary-1 bound, setup time
    (one timed pass, no tracing) and peak traced memory (a separate tracemalloc pass,
    because tracing slows setup about 10x), and the exact value V*(x0).
  * Check: states visited <= bound in every cell.
Writes writeup/juli/horizon_delay_scaling.csv.
"""

import csv
import sys
import tracemalloc
from pathlib import Path
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.setrecursionlimit(20000)

from cs238.belief_planner import BeliefPlanner, state_bound  # noqa: E402
from cs238.request_model import DELAY_PROBS  # noqa: E402
from cs238.simulator import HospitalGraph, RewardConfig  # noqa: E402

HORIZONS = (20, 30, 40, 60, 80)
D_MAXES = (3, 6, 9)
OUT = Path(__file__).resolve().parent / "horizon_delay_scaling.csv"


def laws():
    yield "default", 3, dict(DELAY_PROBS)
    for d in D_MAXES:
        yield "uniform", d, {k: 1.0 / (d + 1) for k in range(d + 1)}
        yield "fixed", d, {d: 1.0}


def build(delay, horizon, graph, rewards, trace):
    planner = BeliefPlanner(delay, rewards, horizon)
    if trace:
        tracemalloc.start()
    start = perf_counter_ns()
    value = planner.setup(graph)
    ms = (perf_counter_ns() - start) / 1e6
    peak = None
    if trace:
        peak = tracemalloc.get_traced_memory()[1] / 1e6
        tracemalloc.stop()
    return planner, value, ms, peak


def main():
    graph, rewards = HospitalGraph(), RewardConfig(reversal_cost=10)
    rows = []
    for law, d_max, delay in laws():
        for h in HORIZONS:
            planner, value, ms, _ = build(delay, h, graph, rewards, trace=False)
            states = planner.cache_size()
            _, value2, _, peak = build(delay, h, graph, rewards, trace=True)
            assert abs(value - value2) < 1e-9
            bound = state_bound(graph, h, delay)
            assert states <= bound, (law, d_max, h, states, bound)
            rows.append({"law": law, "d_max": d_max, "horizon": h, "states": states,
                         "bound": bound, "fraction_of_bound": round(states / bound, 4),
                         "setup_s": round(ms / 1000, 3), "us_per_state": round(1000 * ms / states, 2),
                         "peak_mb": round(peak, 1), "exact_value": round(value, 4)})
            print(rows[-1], flush=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
