"""Exact reward anchors for the main grid (no simulation, no randomness).

Usage:
    python -m experiments.run_value_anchors

For each (delay profile, reversal cost) it writes the exact expected reward of
  - no_query:   the best policy that never queries (MOVE and WAIT only);
  - planner:    the exact belief-state planner (optimal with costly queries);
  - full_info:  the fully observed MDP, where z_t is known for free at every
                decision. This upper-bounds every policy.
Writes results/value_anchors/summary.csv.
"""

from cs238.belief_planner import BeliefPlanner
from cs238.pomdp_baselines import QMDPPolicy, _NoQueryPlanner
from cs238.request_model import ACT
from cs238.simulator import SUPPLY, HospitalGraph, Position, RewardConfig
from experiments.common import DELAY_PROFILES, HORIZON, RESULTS, REVERSAL_COSTS, write_csv

OUT = RESULTS / "value_anchors"


def main():
    graph, rows = HospitalGraph(), []
    for profile, delay in DELAY_PROFILES.items():
        for cost in REVERSAL_COSTS:
            rewards = RewardConfig(reversal_cost=cost)
            planner = BeliefPlanner(delay, rewards, HORIZON)
            no_query = _NoQueryPlanner(delay, rewards, HORIZON)
            qmdp = QMDPPolicy(delay, rewards, HORIZON)
            qmdp.setup(graph)
            row = {
                "delay_profile": profile, "reversal_cost": cost,
                "no_query": no_query.setup(graph),
                "planner": planner.setup(graph),
                # z_0 = ACT is known at the start, so the full-information value is V(0, SUPPLY, ACT).
                "full_info": qmdp.value(0, Position(SUPPLY), ACT),
            }
            assert row["no_query"] <= row["planner"] + 1e-9 <= row["full_info"] + 2e-9, row
            rows.append(row)
            print(f"{profile:9s} c_rev={cost:2d}  no_query {row['no_query']:7.3f}  "
                  f"planner {row['planner']:7.3f}  full_info {row['full_info']:7.3f}")
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "summary.csv", rows, list(rows[0]))


if __name__ == "__main__":
    main()
