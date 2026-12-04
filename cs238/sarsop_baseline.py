"""SARSOP (Kurniawati, Hsu and Lee, 2008) baseline.

Export the problem as a flat POMDP, solve it offline with pomdpsol
(github.com/AdaCompNUS/sarsop), and act with the alpha vectors.

Flat state is (t, position, z, pending) plus an absorbing END state.
    pending = NONE          no reply in flight
            = ("got", j)    a reply with status j just arrived. It acts like
                            NONE but lets the observation depend on the state.
            = (j, k)        a reply with status j arrives in k >= 1 steps
Time is in the state, so the horizon is exact.

move_labels="nodes" (the default) has MOVE to each node, WAIT and QUERY.
"neighbors" instead labels moves as the i-th legal target, for large graphs.
An illegal action acts like WAIT plus ILLEGAL_COST, so no optimal policy
uses it. Rewards are expected immediate rewards R(s, a). Movement, payoffs
and timing match belief_planner.py.
"""

import re
import xml.etree.ElementTree as ET

import numpy as np

from .belief_planner import BeliefPlanner
from .request_model import ACT, INV, T_Z
from .request_model import STATE_NAMES as STATUS
from .simulator import MOVE, QUERY, SUPPLY, TERMINAL_NODES, WAIT, Action, Position

NONE = "none"
END = "END"
ILLEGAL_COST = 1000.0


class FlatModel:
    def __init__(self, graph, delay_probs, rewards=None, horizon=20, T=T_Z, move_labels="nodes"):
        if move_labels not in ("nodes", "neighbors"):
            raise ValueError("move_labels must be 'nodes' or 'neighbors'")
        self.m = BeliefPlanner(delay_probs, rewards, horizon, T)
        self.m.graph = graph
        self.R, self.H, self.T = self.m.R, horizon, self.m.T
        self.nodes = sorted(graph.adj)
        self.move_labels = move_labels
        if move_labels == "nodes":
            moves = [Action(MOVE, n) for n in self.nodes]
        else:
            moves = [("move", i) for i in range(max(len(graph.neighbors(n)) for n in self.nodes))]
        self.actions = moves + [Action(WAIT), Action(QUERY)]
        self.start = (0, Position(SUPPLY), ACT, NONE)
        self._build()

    # ---- dynamics -------------------------------------------------------------
    def outcomes(self, state, action):
        """Return [(prob, next_state, reward)] for one step.

        The reward includes that outcome's terminal payoff and lateness cost.
        """
        if state == END:
            return [(1.0, END, 0.0)]
        t, pos, z, pend = state
        in_flight = isinstance(pend, tuple) and pend[0] != "got"
        legal = self.m.legal_actions(pos, pend if in_flight else None)
        action = self.concrete(action, pos)
        r0 = 0.0
        if action is None or action not in legal:
            action, r0 = Action(WAIT), -ILLEGAL_COST
        if action.kind == MOVE:
            pos1, rev = self.m.advance(pos, action.target)
            r0 -= self.R.move_cost + (self.R.reversal_cost if rev else 0.0)
        elif action.kind == WAIT:
            pos1, r0 = pos, r0 - self.R.wait_cost
        else:
            pos1, r0 = pos, r0 - self.R.query_cost
        t1 = t + 1
        out = []
        for z1 in range(3):
            pz = self.T[z, z1]
            if pz == 0:
                continue
            r = r0 - (self.R.lateness_cost if self.R.lateness_cost and z1 != INV else 0.0)
            # Next pending values and their probabilities.
            if in_flight:
                j, k = pend
                branches = [(1.0, ("got", j) if k == 1 else (j, k - 1))]
            elif action.kind == QUERY:
                branches = [(p, ("got", z1) if d == 0 else (z1, d)) for d, p in self.m.delay.items()]
            else:
                branches = [(1.0, NONE)]
            for pb, pend1 in branches:
                if action.kind == MOVE and pos1.at_node and pos1.u in TERMINAL_NODES:
                    out.append((pz * pb, END, r + self.m.payoff[pos1.u][z1]))
                elif t1 >= self.H:
                    out.append((pz * pb, END, r + self.R.timeout))
                else:
                    out.append((pz * pb, (t1, pos1, z1, pend1), r))
        return out

    def concrete(self, action, pos):
        """Return the simulator action an exported action means at pos.

        Return None if it names a neighbour that does not exist.
        """
        if isinstance(action, Action):
            return action
        targets = [a for a in self.m.legal_actions(pos, None) if a.kind == MOVE]
        return targets[action[1]] if action[1] < len(targets) else None

    def _build(self):
        """List the states reachable from the start under any actions."""
        index, frontier = {self.start: 0}, [self.start]
        while frontier:
            nxt = []
            for s in frontier:
                for a in self.actions:
                    for _, s1, _ in self.outcomes(s, a):
                        if s1 != END and s1 not in index:
                            index[s1] = len(index)
                            nxt.append(s1)
            frontier = nxt
        index[END] = len(index)
        self.index = index
        self.states = sorted(index, key=index.get)

    @staticmethod
    def observation(state):
        return STATUS[state[3][1]] if state != END and isinstance(state[3], tuple) and \
            state[3][0] == "got" else NONE

    # ---- export ---------------------------------------------------------------
    def state_name(self, s):
        return f"s{self.index[s]}"

    def write_pomdp(self, path, discount=1.0):
        names = [self.state_name(s) for s in self.states]
        acts = [f"a{i}" for i in range(len(self.actions))]
        obs = [NONE] + list(STATUS)
        with open(path, "w") as f:
            f.write(f"discount: {discount}\nvalues: reward\n")
            f.write(f"states: {' '.join(names)}\nactions: {' '.join(acts)}\n")
            f.write(f"observations: {' '.join(obs)}\n")
            f.write(f"start include: {self.state_name(self.start)}\n\n")
            for ai, a in enumerate(self.actions):
                for s in self.states:
                    probs, exp_r = {}, 0.0
                    for p, s1, r in self.outcomes(s, a):
                        probs[s1] = probs.get(s1, 0.0) + p
                        exp_r += p * r
                    sn = self.state_name(s)
                    for s1, p in probs.items():
                        f.write(f"T: a{ai} : {sn} : {self.state_name(s1)} {p:.12g}\n")
                    if exp_r:
                        f.write(f"R: a{ai} : {sn} : * : * {exp_r:.12g}\n")
            for s in self.states:
                f.write(f"O: * : {self.state_name(s)} : {self.observation(s)} 1.0\n")

    # ---- exact belief over flat states ------------------------------------------
    def belief(self, t, pos, s, tau, tp, arrived_now):
        """Exact distribution over flat states given what the robot has seen.

        Inputs are the last report (s, tau), the pending sample time tp or None,
        and whether the last report arrived on this step.
        """
        b = np.zeros(len(self.states))
        if tp is None:
            pend = ("got", s) if arrived_now and tau > 0 else NONE
            for z, p in enumerate(self.m.belief(s, tau, t)):
                if p > 0:
                    b[self._idx((t, pos, z, pend))] += p
            return b
        kmin = t - tp + 1  # not arrived yet, so D >= kmin
        tail = {d: p for d, p in self.m.delay.items() if d >= kmin}
        total = sum(tail.values())
        for j, pj in enumerate(self.m.belief(s, tau, tp)):
            for z, pz in enumerate(self.m.belief(j, tp, t)):
                for d, pd in tail.items():
                    w = pj * pz * pd / total
                    if w > 0:
                        b[self._idx((t, pos, z, (j, tp + d - t)))] += w
        return b

    def _idx(self, state):
        if state not in self.index:
            raise KeyError(f"belief puts mass on unreachable state {state}")
        return self.index[state]


def load_policy(path):
    """Return (actions, alphas). alphas[i] is the vector for action actions[i]."""
    root = ET.parse(path).getroot()
    vecs = root.find("AlphaVector").findall("Vector")
    actions = np.array([int(v.get("action")) for v in vecs])
    alphas = np.array([[float(x) for x in v.text.split()] for v in vecs])
    return actions, alphas


def parse_bounds(log_text):
    """Return the final (time_s, lower, upper) from pomdpsol's progress table."""
    rows = re.findall(r"^\s*([\d.]+)\s+\d+\s+\d+\s+(-?[\d.e+-]+)\s+(-?[\d.e+-]+)\s+",
                      log_text, flags=re.M)
    if not rows:
        raise ValueError("no bounds found in pomdpsol output")
    t, lo, hi = rows[-1]
    return float(t), float(lo), float(hi)


class SARSOPPolicy:
    """Act by the alpha vector that maximizes alpha . b, using the exact flat belief."""

    def __init__(self, model, policy_path, name="sarsop"):
        self.model, self.name = model, name
        self.actions, self.alphas = load_policy(policy_path)

    def reset(self):
        pass

    def act(self, obs, graph):
        rep = obs.last_report
        tp = obs.pending_sample_time if obs.query_pending else None
        b = self.model.belief(obs.t, obs.position, rep.status, rep.sample_time, tp,
                              arrived_now=rep.receive_time == obs.t)
        best = int(self.actions[np.argmax(self.alphas @ b)])
        return self.model.concrete(self.model.actions[best], obs.position)
