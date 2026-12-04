"""Finite-horizon belief-state planner (reference policy, CS238 project).

Exact memoized value iteration over the robot's information state. Under the
model's assumptions, the robot's belief over the request status z depends
only on:
    * the latest received report (status s and its sample time tau), because
      a report pins z_tau exactly, and delays are independent of z, so a
      pending query reveals nothing until it arrives;
    * the current time t:  b_t = one_hot(s) T^(t - tau).
So the planning state is
    (t, position, s, tau, pending_sample_time or None)
and the planner is exact for this model, not an approximation.

Timing matches simulator.py:
    * Every action takes one step, t -> t+1.
    * QUERY at decision t samples z_{t+1}, so its sample time is t+1, and the
      reply arrives at t+1+D.
    * A query with sample time tp that has not arrived by time t' - 1 arrives
      at time t' with probability P(D = t'-tp | D >= t'-tp). For an outstanding
      query of age a = t - tp at decision t, that is P(D = a+1 | D > a).
      For a fresh query (t' = tp), it is P(D = 0).
    * Arriving at a terminal node (only after a MOVE) ends the episode, scored
      with the belief at arrival. Arrival takes priority over timeout.
    * The reversal charge applies once, when travel on J4 -> J3 starts.

Decisions use only the observation, the graph and the known model (T, delay
distribution, rewards). The true status is never read.
"""

from functools import lru_cache

import numpy as np

from request_model import INV, T_Z
from simulator import (MOVE, QUERY, SUPPLY, TERMINAL_NODES, WAIT, Action, DeliveryEnv,
                       Position, RewardConfig)


class BeliefPlanner:
    name = "belief_planner"

    def __init__(self, delay_probs, rewards=None, horizon=20, T=T_Z, discount=1.0):
        self.R = rewards or RewardConfig()
        # Multiplies future values only (the step's own reward, including a
        # terminal payoff, is not discounted). 1.0 is the undiscounted problem
        # the simulator scores; <1 matches solvers that need it (run_sarsop.py).
        self.gamma = discount
        self.H = horizon
        self.T = np.asarray(T, dtype=float)
        self.delay = {int(d): float(p) for d, p in delay_probs.items() if p > 0}
        self.graph = None
        # T^k for k = 0..H, so beliefs are table lookups.
        self.Tpow = [np.linalg.matrix_power(self.T, k) for k in range(horizon + 2)]
        # Terminal payoff per node and true status (same rule as the simulator).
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
        """b_t = one_hot(s) T^(t - tau)."""
        return self.Tpow[t - tau][s]

    def arrival_prob(self, tp, t_next):
        """P(reply with sample time tp arrives at t_next | not arrived before)."""
        k = t_next - tp
        survive = sum(p for d, p in self.delay.items() if d >= k)
        return self.delay.get(k, 0.0) / survive if survive > 0 else 1.0

    def advance(self, pos, target):
        """One MOVE step toward target. Same rule as DeliveryEnv._advance."""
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
        """Every legal action, in tie-break order: MOVE targets, WAIT, QUERY."""
        targets = self.graph.neighbors(pos.u) if pos.at_node else sorted((pos.u, pos.v))
        acts = [Action(MOVE, n) for n in targets] + [Action(WAIT)]
        if pending is None:
            acts.append(Action(QUERY))
        return acts

    # ---- Bellman backup -----------------------------------------------------
    def q_value(self, t, pos, s, tau, tp, action):
        """Expected total future reward of `action` at decision time t."""
        t1 = t + 1
        # Lateness: charged when z_{t+1} is still valid, so its expectation is
        # lateness_cost * P(z_{t+1} != INV) under the current belief.
        r = -self.R.lateness_cost * (1.0 - self.belief(s, tau, t1)[INV]) if self.R.lateness_cost \
            else 0.0
        if action.kind == MOVE:
            new_pos, rev = self.advance(pos, action.target)
            r -= self.R.move_cost + (self.R.reversal_cost if rev else 0.0)
            if new_pos.at_node and new_pos.u in TERMINAL_NODES:
                # Scored with the belief about z_{t+1}; an unseen pending reply
                # is averaged out, so it does not change the expectation.
                return r + float(self.belief(s, tau, t1) @ self.payoff[new_pos.u])
        elif action.kind == WAIT:
            new_pos, r = pos, r - self.R.wait_cost
        else:  # QUERY
            new_pos, r, tp = pos, r - self.R.query_cost, t1
        if t1 >= self.H:
            return r + self.R.timeout
        if tp is None:
            return r + self.gamma * self._value(t1, new_pos, s, tau, None)
        # Branch on whether the pending reply arrives at t1, and on what it says.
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
        """Build the value table from the start state (timed separately)."""
        self.graph = graph
        return self._value(0, Position(SUPPLY), 0, 0, None)

    def reset(self):
        pass  # the value table is reused across episodes in one setting

    def act(self, obs, graph):
        if self.graph is None:
            self.setup(graph)
        s, tau = obs.last_report.status, obs.last_report.sample_time
        tp = obs.pending_sample_time if obs.query_pending else None
        best, best_q = None, -np.inf
        for a in self.legal_actions(obs.position, tp):
            q = self.q_value(obs.t, obs.position, s, tau, tp, a)
            if q > best_q + 1e-9:  # strict: earlier actions win ties
                best, best_q = a, q
        return best

    def cache_size(self):
        return self._value.cache_info().currsize


def num_positions(graph):
    """Nodes plus mid-edge points: an edge of length L has L-1 interior
    points in each direction."""
    return len(graph.adj) + sum(L - 1 for L in graph.length.values())


def state_bound(graph, horizon, delay_probs):
    """Upper bound on planning states (t, position, s, tau, pending):
    t < H, tau <= t, s in 3 states, and pending is None or a query of age
    0..D_max-1 (an older one must already have arrived), so
        N <= 3 * P * (1 + D_max) * H(H+1)/2.
    """
    d_max = max(d for d, p in delay_probs.items() if p > 0)
    return 3 * num_positions(graph) * (1 + d_max) * horizon * (horizon + 1) // 2
