"""Standard POMDP baselines for the delivery problem.

qmdp        Belief-weighted Q-values of the fully observed MDP over
            (t, position, z). QMDP assumes the status is known from the next
            step on, so it never pays for a QUERY. That is expected, not a bug.
voi_myopic  Myopic value of information. W is the best value with no new
            queries. A reply already in flight still counts. The policy
            queries when one query now, then no more, beats never querying.
            Otherwise it acts greedily on W.

Timing and rewards match simulator.py and belief_planner.py.
"""

from functools import lru_cache

import numpy as np

from .belief_planner import BeliefPlanner
from .request_model import INV, T_Z
from .simulator import MOVE, QUERY, SUPPLY, TERMINAL_NODES, WAIT, Action, Position


class QMDPPolicy:
    name = "qmdp"

    def __init__(self, delay_probs, rewards=None, horizon=20, T=T_Z):
        # Reuse the planner's helpers for movement, payoffs and T powers.
        self.model = BeliefPlanner(delay_probs, rewards, horizon, T)
        self.R, self.H, self.T = self.model.R, horizon, self.model.T
        self._v = lru_cache(maxsize=None)(self._v_uncached)

    def setup(self, graph):
        """Build the MDP table for every (t, position, z) reachable from the start."""
        self.model.graph = graph
        return max(self._v(0, Position(SUPPLY), z) for z in range(3))

    def reset(self):
        pass

    # ---- fully observed MDP over (t, position, z) ---------------------------
    def q_mdp(self, t, pos, z, action):
        """Value of `action` at decision t if z_t = z and later statuses are known."""
        m, t1 = self.model, t + 1
        # Expected lateness, charged when z_{t+1} is still valid.
        r = -self.R.lateness_cost * (1.0 - self.T[z][INV]) if self.R.lateness_cost else 0.0
        if action.kind == MOVE:
            new_pos, rev = m.advance(pos, action.target)
            r -= self.R.move_cost + (self.R.reversal_cost if rev else 0.0)
            if new_pos.at_node and new_pos.u in TERMINAL_NODES:
                return r + float(self.T[z] @ m.payoff[new_pos.u])
        else:  # WAIT or QUERY. A query buys nothing when z is known.
            new_pos = pos
            r -= self.R.wait_cost if action.kind == WAIT else self.R.query_cost
        if t1 >= self.H:
            return r + self.R.timeout
        return r + sum(self.T[z, j] * self._v(t1, new_pos, j) for j in range(3) if self.T[z, j] > 0)

    def _v_uncached(self, t, pos, z):
        return max(self.q_mdp(t, pos, z, a) for a in self.model.legal_actions(pos, None))

    def value(self, t, pos, z):
        return self._v(t, pos, z)

    # ---- policy -------------------------------------------------------------
    def act(self, obs, graph):
        if self.model.graph is None:
            self.setup(graph)
        tp = obs.pending_sample_time if obs.query_pending else None
        b = np.asarray(obs.belief, dtype=float)
        best, best_q = None, -np.inf
        for a in self.model.legal_actions(obs.position, tp):  # same tie order as planner
            q = sum(b[z] * self.q_mdp(obs.t, obs.position, z, a) for z in range(3) if b[z] > 0)
            if q > best_q + 1e-9:
                best, best_q = a, q
        return best


class _NoQueryPlanner(BeliefPlanner):
    """Exact planner with only MOVE and WAIT. Its value is W above."""

    def legal_actions(self, pos, pending):
        return [a for a in super().legal_actions(pos, pending) if a.kind != QUERY]


class VOIMyopicPolicy:
    name = "voi_myopic"

    def __init__(self, delay_probs, rewards=None, horizon=20, T=T_Z):
        self.w = _NoQueryPlanner(delay_probs, rewards, horizon, T)

    def setup(self, graph):
        """Build W for states reachable without queries.

        States after a query are filled in lazily during act(), so decision_ms
        includes some table building. Compare cost by setup plus decision time.
        """
        return self.w.setup(graph)

    def reset(self):
        pass

    def query_gain(self, t, pos, s, tau):
        """Q(QUERY) minus the best non-query Q, with no query pending."""
        q_query = self.w.q_value(t, pos, s, tau, None, Action(QUERY))
        return q_query - self.w.value(t, pos, s, tau, None)

    def act(self, obs, graph):
        if self.w.graph is None:
            self.setup(graph)
        s, tau = obs.last_report.status, obs.last_report.sample_time
        tp = obs.pending_sample_time if obs.query_pending else None
        if tp is None and self.query_gain(obs.t, obs.position, s, tau) > 1e-9:
            return Action(QUERY)
        best, best_q = None, -np.inf
        for a in self.w.legal_actions(obs.position, tp):
            q = self.w.q_value(obs.t, obs.position, s, tau, tp, a)
            if q > best_q + 1e-9:
                best, best_q = a, q
        return best
