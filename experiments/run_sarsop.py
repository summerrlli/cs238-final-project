"""Solve every main-grid cell with SARSOP and evaluate the policies.

Usage:
    python -m experiments.run_sarsop --sarsop-bin PATH/pomdpsol --smoke  # default delay, reversal 10, 10 s, seeds 0-19
    python -m experiments.run_sarsop --sarsop-bin PATH/pomdpsol          # 9 cells x time limits 10 s and 60 s

pomdpsol is the reference SARSOP solver (https://github.com/AdaCompNUS/sarsop).
Build it separately. See writeup/juli/REPORT.md for the steps.

SARSOP needs a discount below 1, so the model uses DISCOUNT = 0.9999.
Over at most 20 steps this changes any return by under 0.2%.
SARSOP's bounds are for the discounted problem. The policies are evaluated
undiscounted in the simulator, like every other policy.
We also record the exact planner's value undiscounted (exact_value) and with
the file's discount (exact_discounted_value). SARSOP's bounds must bracket the latter.
--refresh-exact recomputes both columns of bounds.csv without running the solver.

Writes results/sarsop/ (smoke/ for --smoke):
    bounds.csv    per (cell, time limit): states, solver time, lower and upper
                  bound, exact planner value, number of alpha vectors
    episodes.csv  EPISODE_FIELDS, policy sarsop_<limit>s
    summary.csv   per (cell, policy): reward with 95% CI, success, queries
"""

import argparse
import csv
import subprocess
import tempfile
from pathlib import Path

from cs238.belief_planner import BeliefPlanner
from cs238.sarsop_baseline import FlatModel, SARSOPPolicy, load_policy, parse_bounds
from cs238.simulator import HospitalGraph, RewardConfig, make_scenario, run_episode
from experiments.common import (DELAY_PROFILES, EPISODE_FIELDS, EVALUATION_SEEDS, HORIZON,
                                RESULTS, REVERSAL_COSTS, SMOKE_SEEDS, TimedPolicy, episode_row,
                                summarize, write_csv)

OUT = RESULTS / "sarsop"
DISCOUNT = 0.9999
TIME_LIMITS = (10, 60)


def solve(bin_path, model, limit, workdir, tag):
    pomdp, policy, log = (workdir / f"{tag}.{ext}" for ext in ("pomdp", "policy", "log"))
    model.write_pomdp(pomdp, discount=DISCOUNT)
    with open(log, "w") as f:
        subprocess.run([bin_path, str(pomdp), "--timeout", str(limit), "-o", str(policy)],
                       stdout=f, stderr=subprocess.STDOUT, check=True)
    return policy, parse_bounds(log.read_text())


def exact_discounted(profile, cost, graph):
    planner = BeliefPlanner(DELAY_PROFILES[profile], RewardConfig(reversal_cost=cost), HORIZON,
                            discount=DISCOUNT)
    return planner.setup(graph)


def refresh_exact(path):
    """Recompute the exact-value columns of a saved bounds.csv."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    graph = HospitalGraph()
    for r in rows:
        profile, cost = r["delay_profile"], int(r["reversal_cost"])
        r["exact_value"] = BeliefPlanner(DELAY_PROFILES[profile], RewardConfig(reversal_cost=cost),
                                         HORIZON).setup(graph)
        r["exact_discounted_value"] = exact_discounted(profile, cost, graph)
        inside = float(r["lower_bound"]) - 1e-3 <= r["exact_discounted_value"] <= \
            float(r["upper_bound"]) + 1e-3
        print(f"{profile} {cost} {r['time_limit_s']}s: [{r['lower_bound']}, {r['upper_bound']}] "
              f"exact discounted {r['exact_discounted_value']:.4f} {'ok' if inside else 'OUTSIDE'}")
    write_csv(path, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sarsop-bin", help="Path to the pomdpsol binary.")
    parser.add_argument("--refresh-exact", action="store_true",
                        help="Recompute the exact-value columns of the saved bounds.csv.")
    parser.add_argument("--smoke", action="store_true", help="Default delay, reversal 10, 10 s, seeds 0-19.")
    args = parser.parse_args()
    out = OUT / "smoke" if args.smoke else OUT
    if args.refresh_exact:
        refresh_exact(out / "bounds.csv")
        return
    if not args.sarsop_bin:
        parser.error("--sarsop-bin is required to solve")
    if args.smoke:
        cells, limits, seeds = [("default", 10)], (10,), SMOKE_SEEDS
    else:
        cells = [(p, c) for p in DELAY_PROFILES for c in REVERSAL_COSTS]
        limits, seeds = TIME_LIMITS, EVALUATION_SEEDS
    out.mkdir(parents=True, exist_ok=True)
    graph, bounds, rows = HospitalGraph(), [], []
    with tempfile.TemporaryDirectory() as tmp:
        for profile, cost in cells:
            delays, rewards = DELAY_PROFILES[profile], RewardConfig(reversal_cost=cost)
            model = FlatModel(graph, delays, rewards, HORIZON)
            exact = BeliefPlanner(delays, rewards, HORIZON).setup(graph)
            discounted = exact_discounted(profile, cost, graph)
            scenarios = {s: make_scenario(s, HORIZON, delay_probs=delays) for s in seeds}
            for limit in limits:
                tag = f"{profile}_{cost}_{limit}"
                policy_path, (t, lo, hi) = solve(args.sarsop_bin, model, limit, Path(tmp), tag)
                bounds.append({"delay_profile": profile, "reversal_cost": cost,
                               "time_limit_s": limit, "states": len(model.states),
                               "solver_time_s": t, "lower_bound": lo, "upper_bound": hi,
                               "exact_value": exact,
                               "exact_discounted_value": discounted,
                               "alpha_vectors": len(load_policy(policy_path)[0])})
                policy = TimedPolicy(SARSOPPolicy(model, policy_path, name=f"sarsop_{limit}s"))
                for seed, scn in scenarios.items():
                    r = run_episode(policy, scn, graph, rewards)
                    rows.append(episode_row(profile, cost, seed, r, policy))
                print(f"{tag}: bounds [{lo:.3f}, {hi:.3f}] exact {exact:.3f}", flush=True)
    keys = [(r["delay_profile"], r["reversal_cost"], r["seed"], r["policy"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("duplicate episode keys")
    write_csv(out / "bounds.csv", bounds)
    write_csv(out / "episodes.csv", rows, EPISODE_FIELDS)
    write_csv(out / "summary.csv", summarize(rows, ["delay_profile", "reversal_cost", "policy"]))
    print(f"done: {len(rows)} unique rows")


if __name__ == "__main__":
    main()
