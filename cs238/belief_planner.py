"""Finite-horizon belief-state planner (the exact reference policy).

Memoized value iteration over the robot's information state. A report pins
z_tau exactly, and delays do not depend on z, so the belief is
b_t = one_hot(s) T^(t - tau). The state (t, position, s, tau, pending
sample time or None) is therefore exact for this model.

Timing matches simulator.py. QUERY at decision t has sample time t+1.
A pending query with sample time tp arrives at t' with probability
P(D = t'-tp | D >= t'-tp). Terminal arrival happens only after a MOVE, is
scored with the belief at arrival, and wins over timeout. The true status
is never read.
"""

from functools import lru_cache

import numpy as np

from .request_model import INV, T_Z
from .simulator import (ED, MOVE, QUERY, SUPPLY, TERMINAL_NODES, WAIT, Action, DeliveryEnv,
                        Position, RewardConfig)


class BeliefPlanner:
    name = "belief_planner"

    def __init__(self, delay_probs, rewards=None, horizon=20, T=T_Z, discount=1.0):
        self.R = rewards or RewardConfig()
        # Discount on future values only. The step's own reward and terminal
        # payoff are not discounted. 1.0 is what the simulator scores.
        # Values below 1 match solvers that need one (run_sarsop.py).
        self.gamma = discount
        self.H = horizon
        self.T = np.asarray(T, dtype=float)
        self.delay = {int(d): float(p) for d, p in delay_probs.items() if p > 0}
        self.graph = None
        # Precompute T^k for k = 0..H+1, so beliefs are table lookups.
        self.Tpow = [np.linalg.matrix_power(self.T, k) for k in range(horizon + 2)]
        # Terminal payoff per node and true status, same rule as the simulator.
        self.payoff = {n: np.array([self._terminal(n, z) for z in range(3)])
                       for n in TERMINAL_NODES}
        self._value = lru_cache(maxsize=None)(self._value_uncached)

    # ---- model pieces -----------------------------------------------------
    def _terminal(self, node, z):
        outcome = DeliveryEnv._arrival_outcome(node, z)
        return {
            "delivered_correct_ED": self.R.correct_delivery,
            "delivered_correct_ALT": self.R.correct_delivery,
            "wrong_destination": self.R.wrong_destination,
            "delivered_invalid": self.R.invalid_delivery,
            "returned_after_invalid": self.R.return_invalid,
            "abandoned_valid": self.R.abandon_valid,
        }[outcome]

    def belief(self, s, tau, t):
        """Return b_t = one_hot(s) T^(t - tau)."""
        return self.Tpow[t - tau][s]

    def arrival_prob(self, tp, t_next):
        """Chance a reply with sample time tp arrives at t_next, given it has not yet."""
        k = t_next - tp
        survive = sum(p for d, p in self.delay.items() if d >= k)
        return self.delay.get(k, 0.0) / survive if survive > 0 else 1.0

    def advance(self, pos, target):
        """Take one MOVE step toward target. Same rule as DeliveryEnv._advance."""
        g = self.graph
        if pos.at_node:
            u, v, p = pos.u, target, 1
            rev = g.is_reversal(pos.u, target)
        elif target == pos.v:
            u, v, p, rev = pos.u, pos.v, pos.progress + 1, False
        else:  # turn around mid-edge
            u, v = pos.v, pos.u
            p = g.edge_length(pos.u, pos.v) - pos.progress + 1
            rev = g.is_reversal(u, v)
        new = Position(v) if p >= g.edge_length(u, v) else Position(u, v, p)
        return new, rev

    def legal_actions(self, pos, pending):
        """Return legal actions in tie-break order: MOVE targets, WAIT, QUERY."""
        targets = self.graph.neighbors(pos.u) if pos.at_node else sorted((pos.u, pos.v))
        acts = [Action(MOVE, n) for n in targets] + [Action(WAIT)]
        if pending is None:
            acts.append(Action(QUERY))
        return acts

    # ---- Bellman backup -----------------------------------------------------
    def q_value(self, t, pos, s, tau, tp, action):
        """Expected total future reward of `action` at decision time t."""
        t1 = t + 1
        # Lateness is charged when z_{t+1} is still valid.
        # Its expectation is lateness_cost * P(z_{t+1} != INV).
        r = -self.R.lateness_cost * (1.0 - self.belief(s, tau, t1)[INV]) if self.R.lateness_cost \
            else 0.0
        if action.kind == MOVE:
            new_pos, rev = self.advance(pos, action.target)
            r -= self.R.move_cost + (self.R.reversal_cost if rev else 0.0)
            if new_pos.at_node and new_pos.u in TERMINAL_NODES:
                # Scored with the belief about z_{t+1}. An unseen pending reply
                # averages out, so it does not change the expectation.
                return r + float(self.belief(s, tau, t1) @ self.payoff[new_pos.u])
        elif action.kind == WAIT:
            new_pos, r = pos, r - self.R.wait_cost
        else:  # QUERY
            new_pos, r, tp = pos, r - self.R.query_cost, t1
        if t1 >= self.H:
            return r + self.R.timeout
        if tp is None:
            return r + self.gamma * self._value(t1, new_pos, s, tau, None)
        # Branch on whether the pending reply arrives at t1 and what it says.
        q = self.arrival_prob(tp, t1)
        future = (1 - q) * self._value(t1, new_pos, s, tau, tp) if q < 1 else 0.0
        if q > 0:
            b_tp = self.belief(s, tau, tp)  # distribution of the reported status
            future += q * sum(b_tp[j] * self._value(t1, new_pos, j, tp, None)
                              for j in range(3) if b_tp[j] > 0)
        return r + self.gamma * future

    def _value_uncached(self, t, pos, s, tau, tp):
        return max(self.q_value(t, pos, s, tau, tp, a) for a in self.legal_actions(pos, tp))

    def value(self, t, pos, s, tau, tp):
        return self._value(t, pos, s, tau, tp)

    # ---- policy interface ---------------------------------------------------
    def setup(self, graph):
        """Build the value table from the start state. This is timed separately."""
        self.graph = graph
        return self._value(0, Position(SUPPLY), 0, 0, None)

    def reset(self):
        pass  # keep the value table across episodes in one setting

    def act(self, obs, graph):
        if self.graph is None:
            self.setup(graph)
        s, tau = obs.last_report.status, obs.last_report.sample_time
        tp = obs.pending_sample_time if obs.query_pending else None
        best, best_q = None, -np.inf
        for a in self.legal_actions(obs.position, tp):
            q = self.q_value(obs.t, obs.position, s, tau, tp, a)
            if q > best_q + 1e-9:  # strict, so earlier actions win ties
                best, best_q = a, q
        return best

    def cache_size(self):
        return self._value.cache_info().currsize


def num_positions(graph):
    """Count nodes plus mid-edge points. An edge of length L adds L-1 per direction."""
    return len(graph.adj) + sum(L - 1 for L in graph.length.values())


def state_bound(graph, horizon, delay_probs):
    """Upper bound on planning states: N <= 3 * P * (1 + D_max) * H(H+1)/2.

    t < H and tau <= t. A pending query has age below D_max, since an older
    one must have arrived.
    """
    d_max = max(d for d, p in delay_probs.items() if p > 0)
    return 3 * num_positions(graph) * (1 + d_max) * horizon * (horizon + 1) // 2


def next_hop_to_ed(graph, advance, pos):
    """Return the MOVE target that reaches ED soonest without another terminal.

    Ties go to the first in graph order. pomcp.py and despot.py use this
    as their rollout and default move.
    """
    def steps_left(target):
        new = advance(pos, target)[0]
        if new.at_node and new.u in TERMINAL_NODES:
            return 0 if new.u == ED else float("inf")
        return graph.time_to(new, ED)
    targets = graph.neighbors(pos.u) if pos.at_node else sorted((pos.u, pos.v))
    return min(targets, key=steps_left)
