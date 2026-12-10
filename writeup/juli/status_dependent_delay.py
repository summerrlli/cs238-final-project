"""What does assumption A2 (delays independent of the status) buy, and what does breaking it cost?

    python writeup/juli/status_dependent_delay.py [--mc 20000]

Design, fixed before any result was seen.

True model: replies about a request that is INV at the sample time are faster.
With base delay law p (the paper's default or fixed-3 profile), an INV report
has delay 0 with probability rho and otherwise follows p; ACT and RED reports
follow p.  rho in {0, 0.25, 0.5, 0.75, 1}; reversal cost in {0, 10, 20}; the
paper's map, rewards and horizon.

Under this model the state x_t = (t, l, s, tau, tau_p) is still sufficient,
but Lemma 1's belief is not: while a reply sampled at tau_p is pending and
has not arrived by t, the reported status j has posterior weight
    w_j  proportional to  beta_j * P(D_j >= k),  beta = e_s T^(tau_p - tau),
with k = t + 1 - tau_p, and the current status has distribution
    b_u  proportional to  sum_j beta_j P(D_j >= k) T^(u - tau_p)[j, :].
The reply arrives at t+1 with status j with probability
    beta_j P(D_j = k) / sum_i beta_i P(D_i >= k).

Compared, both evaluated EXACTLY under the true model:
  exact   = optimal policy for the true model (StatusDelayPlanner);
  naive   = the paper's planner, which assumes delays follow p for every
            status (BeliefPlanner with delay p), so it ignores what silence says.
Loss = V_exact - V_naive at the start state.  rho = 0 must give loss 0 and
V equal to the paper's planner (checked).

Independent check: Monte Carlo with an environment that draws each query's
delay from the law of the status at its sample time (common random numbers),
for both policies at rho = 1, c_rev = 10, both base profiles.

Writes writeup/juli/status_dependent_delay.csv.
"""

import argparse
import csv
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from cs238.belief_planner import BeliefPlanner  # noqa: E402
from cs238.request_model import ACT, INV  # noqa: E402
from cs238.simulator import (MOVE, QUERY, SUPPLY, TERMINAL_NODES, WAIT, DeliveryEnv,  # noqa: E402
                             HospitalGraph, Position, RewardConfig, Scenario)
from experiments.common import DELAY_PROFILES, HORIZON, REVERSAL_COSTS  # noqa: E402

RHOS = (0.0, 0.25, 0.5, 0.75, 1.0)
BASES = ("default", "fixed_3")


def status_laws(base, rho):
    """Delay law per reported status (ACT, RED, INV) as dicts d -> p."""
    p = {int(d): float(v) for d, v in DELAY_PROFILES[base].items() if v > 0}
    inv = {d: (1 - rho) * v for d, v in p.items()}
    inv[0] = inv.get(0, 0.0) + rho
    return [p, p, {d: v for d, v in inv.items() if v > 0}]


def surv(law, k):
    return sum(v for d, v in law.items() if d >= k)


class StatusDelayPlanner(BeliefPlanner):
    """Exact Bellman backup when the delay law depends on the reported status.

    If `policy` is given, the value is that fixed policy's value under this
    (true) model instead of the optimum.
    """

    def __init__(self, laws, rewards, horizon, policy=None):
        union = {}
        for law in laws:
            for d, v in law.items():
                union[d] = 1.0  # only the support matters to the parent
        super().__init__(union, rewards, horizon)
        assert not self.R.lateness_cost, "this backup omits the lateness term"
        self.laws, self.policy = laws, policy
        self._value = lru_cache(maxsize=None)(self._value_uncached)

    def pending_weights(self, s, tau, tp, k):
        """Unnormalized weights beta_j P(D_j >= k) of the reported status."""
        beta = self.Tpow[tp - tau][s]
        return np.array([beta[j] * surv(self.laws[j], k) for j in range(3)])

    def belief_at(self, s, tau, tp, t_obs, u):
        """Belief about z_u given the information at decision t_obs."""
        if tp is None or tp > t_obs:  # no pending reply, or one just sent: no silence yet
            return self.Tpow[u - tau][s]
        w = self.pending_weights(s, tau, tp, t_obs + 1 - tp)
        w = w / w.sum()
        return w @ self.Tpow[u - tp]

    def q_value(self, t, pos, s, tau, tp, action):
        t1 = t + 1
        if action.kind == MOVE:
            new_pos, rev = self.advance(pos, action.target)
            r = -(self.R.move_cost + (self.R.reversal_cost if rev else 0.0))
            if new_pos.at_node and new_pos.u in TERMINAL_NODES:
                return r + float(self.belief_at(s, tau, tp, t, t1) @ self.payoff[new_pos.u])
        elif action.kind == WAIT:
            new_pos, r = pos, -self.R.wait_cost
        else:
            new_pos, r, tp = pos, -self.R.query_cost, t1
        if t1 >= self.H:
            return r + self.R.timeout
        if tp is None:
            return r + self._value(t1, new_pos, s, tau, None)
        k = t1 - tp  # the reply arrives at t1 iff D = k; it has not arrived before, so D >= k
        beta = self.Tpow[tp - tau][s]
        norm = sum(beta[j] * surv(self.laws[j], k) for j in range(3))
        arrive = [beta[j] * self.laws[j].get(k, 0.0) / norm for j in range(3)]
        stay = 1.0 - sum(arrive)
        future = stay * self._value(t1, new_pos, s, tau, tp) if stay > 1e-12 else 0.0
        future += sum(a * self._value(t1, new_pos, j, tp, None) for j, a in enumerate(arrive) if a > 0)
        return r + future

    def _value_uncached(self, t, pos, s, tau, tp):
        acts = self.legal_actions(pos, tp)
        if self.policy is not None:
            return self.q_value(t, pos, s, tau, tp, choose(self.policy, t, pos, s, tau, tp, acts))
        return max(self.q_value(t, pos, s, tau, tp, a) for a in acts)


def choose(planner, t, pos, s, tau, tp, acts):
    """The planner's action, with BeliefPlanner.act's tie rule (first strict maximum)."""
    best, best_q = None, -np.inf
    for a in acts:
        q = planner.q_value(t, pos, s, tau, tp, a)
        if q > best_q + 1e-9:
            best, best_q = a, q
    return best


class StatusDelayEnv(DeliveryEnv):
    """Draws each query's delay from the law of the status at its sample time."""

    def __init__(self, scenario, uniforms, laws, graph, rewards):
        super().__init__(scenario, graph, rewards)
        self.u, self.laws = uniforms, laws

    def step(self, action):
        if action.kind == QUERY and self.channel.pending is None:
            z = self.scn.z[self.t + 1]
            law = self.laws[z]
            cdf, d = 0.0, max(law)
            for dd in sorted(law):
                cdf += law[dd]
                if self.u[self.queries_sent] < cdf:
                    d = dd
                    break
            delays = list(self.scn.delays)
            delays[self.queries_sent] = d
            self.scn = Scenario(self.scn.z, tuple(delays))
        return super().step(action)


def monte_carlo(policy, laws, graph, rewards, n):
    from cs238.simulator import make_scenario
    total = []
    for seed in range(n):
        scn = make_scenario(10_000 + seed, HORIZON)
        u = np.random.default_rng([20261209, seed]).random(HORIZON)
        env = StatusDelayEnv(scn, u, laws, graph, rewards)
        policy.reset()
        obs = env.observe()
        while not env.done:
            obs, _, _ = env.step(policy.act(obs, env.graph))
        total.append(env.total_reward)
    total = np.array(total)
    return total.mean(), 1.96 * total.std(ddof=1) / np.sqrt(n)


class FixedPolicy:
    """Act like `planner` (its own beliefs) - for the naive policy in simulation."""

    def __init__(self, planner):
        self.p, self.name = planner, planner.name

    def reset(self):
        pass

    def act(self, obs, graph):
        s, tau = obs.last_report.status, obs.last_report.sample_time
        tp = obs.pending_sample_time if obs.query_pending else None
        return choose(self.p, obs.t, obs.position, s, tau, tp, self.p.legal_actions(obs.position, tp))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mc", type=int, default=20000)
    args = ap.parse_args()
    graph, rows = HospitalGraph(), []
    start = (0, Position(SUPPLY), ACT, 0, None)
    for base in BASES:
        for cost in REVERSAL_COSTS:
            rewards = RewardConfig(reversal_cost=cost)
            naive = BeliefPlanner(DELAY_PROFILES[base], rewards, HORIZON)
            v_paper = naive.setup(graph)
            for rho in RHOS:
                laws = status_laws(base, rho)
                exact = StatusDelayPlanner(laws, rewards, HORIZON)
                exact.graph = graph
                v_exact = exact.value(*start)
                evaluator = StatusDelayPlanner(laws, rewards, HORIZON, policy=naive)
                evaluator.graph = graph
                v_naive = evaluator.value(*start)
                if rho == 0:
                    assert abs(v_exact - v_paper) < 1e-9 and abs(v_naive - v_paper) < 1e-9, (base, cost)
                assert v_naive <= v_exact + 1e-9
                rows.append({"base_delay": base, "reversal_cost": cost, "rho": rho,
                             "v_exact": v_exact, "v_naive": v_naive, "loss": v_exact - v_naive,
                             "exact_states": exact.cache_size()})
                print(f"{base:8s} c_rev={cost:2d} rho={rho:.2f}  exact {v_exact:7.3f}  "
                      f"naive {v_naive:7.3f}  loss {v_exact - v_naive:6.3f}  states {exact.cache_size()}")
    out = HERE / "status_dependent_delay.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")
    if args.mc:
        for base in BASES:
            rewards, laws = RewardConfig(reversal_cost=10), status_laws(base, 1.0)
            exact = StatusDelayPlanner(laws, rewards, HORIZON)
            exact.graph = graph
            naive = BeliefPlanner(DELAY_PROFILES[base], rewards, HORIZON)
            naive.setup(graph)
            for name, pol in (("exact", FixedPolicy(exact)), ("naive", FixedPolicy(naive))):
                m, h = monte_carlo(pol, laws, graph, rewards, args.mc)
                print(f"MC {base:8s} rho=1 c_rev=10 {name}: {m:7.3f} +/- {h:.3f} ({args.mc} episodes)")


if __name__ == "__main__":
    main()
