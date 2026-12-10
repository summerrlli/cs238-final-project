"""Where POMCP loses reward, measured against the exact planner's Q-values.

    python writeup/juli/pomcp_regret.py [--sims 1000] [--first 1000] [--n 60]

Selection rule (fixed before looking at results): the first N evaluation seeds
(1000 .. 1000+N-1), default delay, c_rev = 10, the tuned POMCP setting for the
budget (shortest-route rollout; c = 10 at 1,000 simulations), and POMCP's own
search seed equal to the scenario seed, as in experiments/run_pomcp.py.

At each decision with information state x and POMCP action a, the regret is
V*(x) - Q*(x, a) >= 0 from the exact planner. Summed over an episode, its
expectation is the planner's value minus POMCP's value (performance-difference
identity for finite-horizon problems). Writes pomcp_regret.csv (one row per
decision) and prints regret grouped by (position, action).
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cs238.belief_planner import BeliefPlanner  # noqa: E402
from cs238.pomcp import POMCPPolicy  # noqa: E402
from cs238.simulator import HospitalGraph, RewardConfig, make_scenario, run_episode  # noqa: E402
from experiments.common import DELAY_PROFILES, HORIZON  # noqa: E402

TUNED = {100: (100.0, "to_ed"), 1000: (10.0, "to_ed"), 10000: (100.0, "to_ed")}


class Recorder:
    """Run POMCP and log the exact regret of every decision it makes."""

    def __init__(self, pomcp, planner, seed, log):
        self.p, self.q, self.seed, self.log = pomcp, planner, seed, log
        self.name = pomcp.name

    def reset(self):
        self.p.reset()

    def act(self, obs, graph):
        a = self.p.act(obs, graph)
        s, tau = obs.last_report.status, obs.last_report.sample_time
        tp = obs.pending_sample_time if obs.query_pending else None
        v = self.q.value(obs.t, obs.position, s, tau, tp)
        qa = self.q.q_value(obs.t, obs.position, s, tau, tp, a)
        self.log.append({"seed": self.seed, "t": obs.t, "position": str(obs.position),
                         "action": str(a), "regret": v - qa})
        return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=1000)
    ap.add_argument("--first", type=int, default=1000)
    ap.add_argument("--n", type=int, default=60)
    args = ap.parse_args()
    graph, delay = HospitalGraph(), DELAY_PROFILES["default"]
    rewards = RewardConfig(reversal_cost=10)
    planner = BeliefPlanner(delay, rewards, HORIZON)
    v0 = planner.setup(graph)
    c, rollout = TUNED[args.sims]
    log, totals = [], []
    for seed in range(args.first, args.first + args.n):
        pomcp = POMCPPolicy(delay, rewards, HORIZON, n_sims=args.sims, c=c, rollout=rollout, seed=seed)
        pomcp.setup(graph)
        r = run_episode(Recorder(pomcp, planner, seed, log), make_scenario(seed, HORIZON, delay_probs=delay),
                        graph, rewards)
        totals.append((seed, r.total_reward))
    out = Path(__file__).with_name(f"pomcp_regret_{args.sims}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    total = sum(row["regret"] for row in log)
    groups = defaultdict(float)
    for row in log:
        groups[(row["position"], row["action"])] += row["regret"]
    print(f"seeds {args.first}-{args.first + args.n - 1}, {args.sims} sims, c={c}, rollout={rollout}")
    print(f"planner V(0) = {v0:.3f}; POMCP mean reward = {sum(t for _, t in totals) / len(totals):.3f}")
    print(f"total regret {total:.2f} over {len(log)} decisions; mean per episode {total / args.n:.2f}")
    for (pos, act), reg in sorted(groups.items(), key=lambda kv: -kv[1])[:8]:
        print(f"  {pos:12s} {act:14s} {reg:8.2f}  ({100 * reg / total:5.1f}%)")
    print("episode rewards:", totals[:5], "...")


if __name__ == "__main__":
    main()
