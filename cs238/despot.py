"""Anytime regularized DESPOT (Ye, Somani, Hsu and Lee, JAIR 2017).

A second online POMDP solver.

Each decision builds a new DESPOT from K scenarios. A scenario is a root
state plus a stream of uniform random numbers that fixes later outcomes.
Search follows the paper (Algorithms 1-6, Appendix B). It picks the action
with the best upper bound and the branch with the largest
WEU(b) = gap(b) - xi * |Phi_b|/K * gap(root). A node is pruned to the
default policy when an ancestor has U_util(b') - count * lambda <= its
default value. The final action has the best lower bound, unless the
default policy's value is higher.

Conventions follow the reference C++ code (github.com/AdaCompNUS/despot).
Node values are weighted by |Phi_b|/K. lambda is subtracted once per action
node and in mu0 = max(l0, W * U0 - lambda). Bounds only tighten in backup.
There is no discount, so tree depth is the time left.

U0 is hindsight optimisation (paper Eq. 14): the best return per scenario
when its status sequence is known. L0 runs a default policy on the node's
scenarios. "to_ed" drives to ED and never queries. "mode_mdp" acts
optimally for the MDP at the most common status. Root sampling is exact,
as in pomcp.py.
"""

from functools import lru_cache, partial

import numpy as np

from .belief_planner import BeliefPlanner, next_hop_to_ed
from .pomdp_baselines import QMDPPolicy
from .request_model import INV, T_Z
from .simulator import MOVE, QUERY, TERMINAL_NODES, WAIT, Action

DEFAULTS = ("to_ed", "mode_mdp")
NO_OBS = -1


class _VNode:
    __slots__ = ("t", "pos", "tp", "k", "z", "pj", "pt", "weight", "default_value",
                 "default_action", "lower", "upper", "util", "children", "parent")

    def __init__(self, t, pos, tp, k, z, pj, pt, weight, parent):
        self.t, self.pos, self.tp = t, pos, tp
        self.k, self.z, self.pj, self.pt = k, z, pj, pt  # per-scenario arrays
        self.weight, self.parent = weight, parent
        self.children = None  # action -> _QNode once expanded


class _QNode:
    __slots__ = ("action", "step_reward", "lower", "upper", "util", "children", "parent")

    def __init__(self, action, parent):
        self.action, self.parent = action, parent
        self.children = {}  # observation -> _VNode


class DESPOTPolicy:
    def __init__(self, delay_probs, rewards=None, horizon=20, T=T_Z, *, K=500, max_trials=1000,
                 lam=0.0, xi=0.95, default="to_ed", seed=0):
        if default not in DEFAULTS:
            raise ValueError(f"default must be one of {DEFAULTS}")
        # The planner supplies movement, payoffs and T powers.
        # Its value table is never built.
        self.m = BeliefPlanner(delay_probs, rewards, horizon, T)
        self.R, self.H = self.m.R, horizon
        self.K, self.max_trials, self.lam, self.xi, self.default = K, max_trials, lam, xi, default
        self.name = f"despot_{default}_{max_trials}"
        self.rng = np.random.default_rng(seed)
        self.T_cum = np.cumsum(self.m.T, axis=1)
        self.delays = np.array(sorted(self.m.delay))
        self.delay_p = np.array([self.m.delay[d] for d in self.delays])
        self.delay_cum = np.cumsum(self.delay_p)
        self.graph = None
        self.trials = []  # explorations used per decision, for diagnostics

    # ---- setup ---------------------------------------------------------------
    def setup(self, graph):
        self.graph = self.m.graph = graph
        self._advance = lru_cache(maxsize=None)(self.m.advance)
        self._legal = lru_cache(maxsize=None)(self.m.legal_actions)
        self._next_hop = lru_cache(maxsize=None)(partial(next_hop_to_ed, graph, self._advance))
        self._hindsight = lru_cache(maxsize=None)(self._hindsight_uncached)
        if self.default == "mode_mdp":
            self.qmdp = QMDPPolicy(self.m.delay, self.R, self.H, self.m.T)
            self.qmdp.setup(graph)
            self._mdp_action = lru_cache(maxsize=None)(self._mdp_action_uncached)

    def reset(self):
        pass  # the tree is rebuilt each decision. The RNG keeps running.

    def _mdp_action_uncached(self, t, pos, z):
        best, best_q = None, -np.inf
        for a in self._legal(pos, None):
            if a.kind == QUERY:  # worthless when the status is known
                continue
            q = self.qmdp.q_mdp(t, pos, z, a)
            if q > best_q + 1e-9:
                best, best_q = a, q
        return best

    # ---- deterministic simulative model -----------------------------------------
    def _move(self, pos, action):
        """Return (new position, shared reward part, terminal node or None)."""
        R = self.R
        if action.kind == MOVE:
            pos1, rev = self._advance(pos, action.target)
            r = -R.move_cost - (R.reversal_cost if rev else 0.0)
            term = pos1.u if pos1.at_node and pos1.u in TERMINAL_NODES else None
            return pos1, r, term
        return pos, -(R.wait_cost if action.kind == WAIT else R.query_cost), None

    def _next_status(self, z, t, k):
        """Return z_{t+1} for each scenario k, from its stream."""
        # Clamp in case a row's cumulative sum rounds to just below 1.
        return np.minimum((self.U[k, t, 0][:, None] > self.T_cum[z]).sum(axis=1), len(self.T_cum) - 1)

    def _trajectories(self, t0, z0):
        """Return each scenario's status at times t0..H.

        Actions do not affect the status, so this is fixed per search.
        """
        Z = np.zeros((self.K, self.H + 1), dtype=np.int64)
        Z[:, t0] = z0
        k = np.arange(self.K)
        for t in range(t0, self.H):
            Z[:, t + 1] = self._next_status(Z[:, t], t, k)
        # Ids of the distinct future sequences Z[k, t:] for each t.
        self.suffix_rows, self.suffix_id = {}, np.zeros_like(Z)
        for t in range(t0, self.H + 1):
            rows, inv = np.unique(Z[:, t:], axis=0, return_inverse=True)
            self.suffix_rows[t], self.suffix_id[:, t] = rows, inv.ravel()
        return Z

    def _step(self, t, pos, k, z, pj, pt, action):
        """Step every scenario at a node.

        Return (pos', z', pj', pt', obs, reward per scenario, done).
        pt = -1 means no reply is in flight.
        """
        pos1, r0, term = self._move(pos, action)
        t1 = t + 1
        z1 = self.Z[k, t1]
        r = np.full(len(k), r0)
        if self.R.lateness_cost:
            r -= self.R.lateness_cost * (z1 != INV)
        if action.kind == QUERY:
            index = (self.U[k, t, 1][:, None] > self.delay_cum).sum(axis=1)
            d = self.delays[np.minimum(index, len(self.delays) - 1)]
            pj, pt = z1.copy(), t1 + d
        arrived = pt == t1
        obs = np.where(arrived, pj, NO_OBS)
        pt = np.where(arrived, -1, pt)
        if term is not None:
            return pos1, z1, pj, pt, obs, r + self.m.payoff[term][z1], True
        if t1 >= self.H:
            return pos1, z1, pj, pt, obs, r + self.R.timeout, True
        return pos1, z1, pj, pt, obs, r, False

    # ---- bounds ---------------------------------------------------------------
    def _default_action(self, t, pos, z):
        if self.default == "to_ed":
            return Action(MOVE, self._next_hop(pos))
        mode = int(np.bincount(z, minlength=3).argmax())
        return self._mdp_action(t, pos, mode)

    def _default_value(self, node):
        """Return (first action, summed return) of the default policy at a node.

        All scenarios share one action sequence, as in the reference code.
        to_ed returns depend only on (t, pos), so they are cached per search.
        """
        if self.default == "to_ed":
            key = (node.t, node.pos)
            if key not in self._lb_cache:
                k = np.arange(self.K)
                self._lb_cache[key] = self._rollout(node.t, node.pos, k, self.Z[k, node.t],
                                                    np.zeros(self.K, dtype=np.int64),
                                                    np.full(self.K, -1, dtype=np.int64))
            first, ret = self._lb_cache[key]
            return first, float(ret[node.k].sum())
        first, ret = self._rollout(node.t, node.pos, node.k, node.z, node.pj, node.pt)
        return first, float(ret.sum())

    def _rollout(self, t, pos, k, z, pj, pt):
        first, total = None, np.zeros(len(k))
        while True:
            a = self._default_action(t, pos, z)
            first = first or a
            pos, z, pj, pt, _, r, done = self._step(t, pos, k, z, pj, pt, a)
            total += r
            t += 1
            if done:
                return first, total

    def _hindsight_uncached(self, t, pos, zs):
        """Best return from (t, pos) when z_t..z_H = zs is known in advance."""
        best = -np.inf
        for a in self._legal(pos, None):
            pos1, r, term = self._move(pos, a)
            z1 = zs[1]
            if self.R.lateness_cost and z1 != INV:
                r -= self.R.lateness_cost
            if term is not None:
                v = r + self.m.payoff[term][z1]
            elif t + 1 >= self.H:
                v = r + self.R.timeout
            else:
                v = r + self._hindsight(t + 1, pos1, zs[1:])
            best = max(best, v)
        return best

    def _upper_value(self, node):
        """Summed hindsight-optimal return over the node's scenarios."""
        key = (node.t, node.pos)
        if key not in self._ub_cache:
            self._ub_cache[key] = np.array([
                self._hindsight(node.t, node.pos, tuple(int(x) for x in row))
                for row in self.suffix_rows[node.t]])
        return float(self._ub_cache[key][self.suffix_id[node.k, node.t]].sum())

    def _init_bounds(self, node):
        # weight * mean is sum / K.
        node.default_action, v = self._default_value(node)
        node.default_value = node.lower = v / self.K
        node.util = self._upper_value(node) / self.K
        node.upper = max(node.util - self.lam, node.lower)

    # ---- tree search (Appendix B; reference despot.cpp) ----------------------------
    def _expand(self, node):
        node.children = {}
        for a in self._legal(node.pos, node.tp):
            q = node.children[a] = _QNode(a, node)
            pos1, z1, pj1, pt1, obs, r, done = self._step(node.t, node.pos, node.k, node.z,
                                                          node.pj, node.pt, a)
            q.step_reward = float(r.sum()) / self.K - self.lam
            q.lower = q.upper = q.step_reward
            if not done:
                tp1 = node.t + 1 if a.kind == QUERY else node.tp
                for o in np.unique(obs):
                    sel = obs == o
                    child = _VNode(node.t + 1, pos1, tp1 if o == NO_OBS else None,
                                   node.k[sel], z1[sel], pj1[sel], pt1[sel],
                                   sel.sum() / self.K, q)
                    self._init_bounds(child)
                    q.children[int(o)] = child
                    q.lower += child.lower
                    q.upper += child.upper
            q.util = q.upper + self.lam

    def _update_v(self, v):
        if v.children is None:
            return
        qs = v.children.values()
        v.lower = max(v.lower, v.default_value, *(q.lower for q in qs))
        v.upper = min(v.upper, max(v.default_value, *(q.upper for q in qs)))
        v.util = min(v.util, max(q.util for q in qs))

    @staticmethod
    def _update_q(q, lam):
        ch = q.children.values()
        q.lower = max(q.lower, q.step_reward + sum(c.lower for c in ch))
        q.upper = min(q.upper, q.step_reward + sum(c.upper for c in ch))
        q.util = min(q.util, q.step_reward + lam + sum(c.util for c in ch))

    def _backup(self, v):
        while True:
            self._update_v(v)
            q = v.parent
            if q is None:
                return
            self._update_q(q, self.lam)
            v = q.parent

    def _weu(self, v):
        return (v.upper - v.lower) - self.xi * v.weight * (self.root.upper - self.root.lower)

    def _find_blocker(self, v):
        count = 1
        while v is not None:
            if v.util - count * self.lam <= v.default_value:
                return v
            count += 1
            v = v.parent.parent if v.parent is not None else None
        return None

    @staticmethod
    def _make_default(v):
        v.lower = v.upper = v.util = v.default_value

    def _exploit_blockers(self, v):
        if self.lam <= 0:
            return
        while v is not None:
            blocker = self._find_blocker(v)
            if blocker is None:
                return
            if v.parent is None or blocker is v:
                self._make_default(v)
            else:
                for sib in v.parent.children.values():
                    self._make_default(sib)
            self._backup(v)
            v = v.parent.parent if v.parent is not None else None

    def _trial(self):
        cur = self.root
        while True:
            self._exploit_blockers(cur)
            if cur.upper - cur.lower <= 0:
                break
            if cur.children is None:
                self._expand(cur)
            q = max(cur.children.values(), key=lambda x: x.upper)
            if not q.children:
                break
            cur = max(q.children.values(), key=self._weu)
            if not (cur.t < self.H and self._weu(cur) > 0):
                break
        return cur

    def sample_root(self, t, s, tau, tp, n):
        """Draw n exact samples of (z_t, reported status, arrival time).

        This is the same sampler as pomcp.py, vectorized.
        """
        rng, m = self.rng, self.m

        def draw(p, size):
            return np.minimum((rng.random(size)[:, None] > np.cumsum(p)).sum(axis=1), len(p) - 1)

        if tp is None:
            return draw(m.belief(s, tau, t), n), np.zeros(n, dtype=np.int64), \
                np.full(n, -1, dtype=np.int64)
        j = draw(m.belief(s, tau, tp), n)
        z = np.empty(n, dtype=np.int64)
        for jj in range(3):
            sel = j == jj
            if sel.any():
                z[sel] = draw(m.belief(jj, tp, t), int(sel.sum()))
        ok = self.delays >= t - tp + 1  # not arrived yet
        d = self.delays[ok][draw(self.delay_p[ok] / self.delay_p[ok].sum(), n)]
        return z, j, tp + d

    def search(self, t, pos, s, tau, tp):
        """Build the DESPOT and return the root."""
        self.U = self.rng.random((self.K, self.H + 1, 2))
        z, pj, pt = self.sample_root(t, s, tau, tp, self.K)
        self.Z = self._trajectories(t, z)
        self._ub_cache, self._lb_cache = {}, {}
        self.root = _VNode(t, pos, tp, np.arange(self.K), z, pj, pt, 1.0, None)
        self._init_bounds(self.root)
        n = 0
        while n < self.max_trials and self.root.upper - self.root.lower > 1e-6:
            self._backup(self._trial())
            n += 1
        self.trials.append(n)
        return self.root

    def act(self, obs, graph):
        if self.graph is None:
            self.setup(graph)
        s, tau = obs.last_report.status, obs.last_report.sample_time
        tp = obs.pending_sample_time if obs.query_pending else None
        root = self.search(obs.t, obs.position, s, tau, tp)
        if root.children is None:
            return root.default_action
        q = max(root.children.values(), key=lambda x: x.lower)
        return root.default_action if root.default_value > q.lower else q.action
