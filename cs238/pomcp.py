"""POMCP (Silver and Veness, 2010), an online POMDP solver.

It is compared with the exact planner.

Each decision runs `n_sims` simulations. Each samples a root state, descends
the tree with UCB1, expands one node, and finishes with a rollout. The action
with the best mean return wins. Returns are undiscounted, as in the simulator.

Hidden state is z_t plus any in-flight reply (status j, arrival time).
The observation is the arriving reply's status, or None.

Root states are sampled from the exact belief (writeup/juli/theory.tex,
Lemma 1) instead of a particle filter. With a reply pending from tp:
    j ~ e_s T^(tp - tau),   z_t | j ~ e_j T^(t - tp),   D >= t - tp + 1.
So any gap to the exact planner comes from the tree search.

Rollouts: "random" picks a uniform legal action (the POMCP default).
"to_ed" follows a shortest route to ED and never queries.
"""

import random
from functools import lru_cache, partial
from math import log, sqrt

import numpy as np

from .belief_planner import BeliefPlanner, next_hop_to_ed
from .request_model import INV, T_Z
from .simulator import MOVE, QUERY, TERMINAL_NODES, WAIT, Action

ROLLOUTS = ("random", "to_ed")


class _Node:
    __slots__ = ("n", "children")

    def __init__(self):
        self.n = 0
        self.children = {}  # action -> _ActionNode


class _ActionNode:
    __slots__ = ("n", "value", "children")

    def __init__(self):
        self.n, self.value = 0, 0.0
        self.children = {}  # observation -> _Node


def _draw(cum, u):
    """Index of the first cumulative probability >= u."""
    for i, c in enumerate(cum):
        if u <= c:
            return i
    return len(cum) - 1


class POMCPPolicy:
    def __init__(self, delay_probs, rewards=None, horizon=20, T=T_Z, *, n_sims=1000,
                 c=100.0, rollout="to_ed", seed=0):
        if rollout not in ROLLOUTS:
            raise ValueError(f"rollout must be one of {ROLLOUTS}")
        # The planner supplies movement, payoffs and T powers.
        # Its value table is never built.
        self.m = BeliefPlanner(delay_probs, rewards, horizon, T)
        self.R, self.H = self.m.R, horizon
        self.n_sims, self.c, self.rollout = n_sims, c, rollout
        self.name = f"pomcp_{rollout}_{n_sims}"
        self.rng = random.Random(seed)
        self.T_cum = [np.cumsum(row) for row in self.m.T]
        delays = sorted(self.m.delay)
        self.delays = delays
        self.delay_p = [self.m.delay[d] for d in delays]
        self.delay_cum = np.cumsum(self.delay_p)
        self.graph = None

    # ---- setup ---------------------------------------------------------------
    def setup(self, graph):
        self.graph = self.m.graph = graph
        self._advance = lru_cache(maxsize=None)(self.m.advance)
        self._next_hop = lru_cache(maxsize=None)(partial(next_hop_to_ed, graph, self._advance))

    def reset(self):
        pass  # the tree is rebuilt each decision. The RNG keeps running.

    # ---- model ---------------------------------------------------------------
    def sample_root(self, t, s, tau, tp):
        """Sample (z_t, pending) exactly from the observable history."""
        rng = self.rng
        if tp is None:
            return _draw(np.cumsum(self.m.belief(s, tau, t)), rng.random()), None
        j = _draw(np.cumsum(self.m.belief(s, tau, tp)), rng.random())
        z = _draw(np.cumsum(self.m.belief(j, tp, t)), rng.random())
        k = t - tp + 1  # the reply has not arrived, so D >= k
        ds = [(d, p) for d, p in zip(self.delays, self.delay_p) if d >= k]
        total = sum(p for _, p in ds)
        u, acc, d = rng.random() * total, 0.0, ds[-1][0]
        for dd, p in ds:
            acc += p
            if u <= acc:
                d = dd
                break
        return z, (j, tp + d)

    def step(self, t, pos, z, pend, action):
        """Take one simulator step. Return (pos', z', pend', obs, reward, done)."""
        R, rng = self.R, self.rng
        if action.kind == MOVE:
            pos1, rev = self._advance(pos, action.target)
            r = -R.move_cost - (R.reversal_cost if rev else 0.0)
        elif action.kind == WAIT:
            pos1, r = pos, -R.wait_cost
        else:
            pos1, r = pos, -R.query_cost
        t1 = t + 1
        z1 = _draw(self.T_cum[z], rng.random())
        if R.lateness_cost and z1 != INV:
            r -= R.lateness_cost
        if action.kind == QUERY:
            d = self.delays[_draw(self.delay_cum, rng.random())]
            pend = (z1, t1 + d)
        obs = None
        if pend is not None and pend[1] == t1:
            obs, pend = pend[0], None
        if action.kind == MOVE and pos1.at_node and pos1.u in TERMINAL_NODES:
            return pos1, z1, pend, obs, r + self.m.payoff[pos1.u][z1], True
        if t1 >= self.H:
            return pos1, z1, pend, obs, r + R.timeout, True
        return pos1, z1, pend, obs, r, False

    def legal(self, pos, pend):
        return self.m.legal_actions(pos, pend)

    def rollout_action(self, pos, pend):
        if self.rollout == "random":
            acts = self.legal(pos, pend)
            return acts[self.rng.randrange(len(acts))]
        return Action(MOVE, self._next_hop(pos))

    # ---- search --------------------------------------------------------------
    def _rollout(self, t, pos, z, pend):
        total = 0.0
        while True:
            pos, z, pend, _, r, done = self.step(t, pos, z, pend, self.rollout_action(pos, pend))
            total += r
            t += 1
            if done:
                return total

    def _simulate(self, node, t, pos, z, pend):
        acts = self.legal(pos, pend)
        untried = [a for a in acts if a not in node.children]
        if untried:
            a = untried[0]
            child = node.children[a] = _ActionNode()
            pos1, z1, pend1, obs, r, done = self.step(t, pos, z, pend, a)
            ret = r if done else r + self._rollout(t + 1, pos1, z1, pend1)
            if not done:
                child.children.setdefault(obs, _Node())
        else:
            logn = log(node.n)
            a = max(acts, key=lambda x: node.children[x].value +
                    self.c * sqrt(logn / node.children[x].n))
            child = node.children[a]
            pos1, z1, pend1, obs, r, done = self.step(t, pos, z, pend, a)
            if done:
                ret = r
            else:
                nxt = child.children.get(obs)
                if nxt is None:
                    nxt = child.children[obs] = _Node()
                    ret = r + self._rollout(t + 1, pos1, z1, pend1)
                    # Known quirk: nodes made in the untried branch above start at n = 0.
                    # Kept because the committed POMCP results depend on it.
                    nxt.n += 1
                else:
                    ret = r + self._simulate(nxt, t + 1, pos1, z1, pend1)
        node.n += 1
        child.n += 1
        child.value += (ret - child.value) / child.n
        return ret

    def search(self, t, pos, s, tau, tp):
        """Run the simulations and return the root node."""
        root = _Node()
        for _ in range(self.n_sims):
            z, pend = self.sample_root(t, s, tau, tp)
            self._simulate(root, t, pos, z, pend)
        return root

    def act(self, obs, graph):
        if self.graph is None:
            self.setup(graph)
        s, tau = obs.last_report.status, obs.last_report.sample_time
        tp = obs.pending_sample_time if obs.query_pending else None
        root = self.search(obs.t, obs.position, s, tau, tp)
        acts = self.legal(obs.position, tp)
        return max(acts, key=lambda a: root.children[a].value if a in root.children
                   else -float("inf"))
