"""Seeded random hospital graphs for the scaling study.

Every graph keeps the terminals SUPPLY, ED and ALT, as the simulator expects.
  * Edge lengths are integers in 1..3.
  * Each terminal has one edge, so it is never a stop along the way.
  * The commitment edge (J3, J4) is on a shortest SUPPLY -> ED route.
    The commitment policy only acts in that case.
  * That route takes 7..15 steps, so episodes can finish within horizon 20.
"""

import heapq

import numpy as np

from cs238.simulator import ALT, COMMIT_EDGE, ED, J3, J4, SUPPLY, HospitalGraph
from cs238.simulator import TERMINAL_NODES as TERMINALS


def shortest(edges, src):
    """Dijkstra over an undirected {(a, b): L} map.

    Terminals other than src are reached but not expanded, since arriving ends the episode."""
    adj = {}
    for (a, b), L in edges.items():
        adj.setdefault(a, []).append((b, L))
        adj.setdefault(b, []).append((a, L))
    dist, heap = {src: 0}, [(0, src)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u] or (u != src and u in TERMINALS):
            continue
        for v, L in adj[u]:
            if d + L < dist.get(v, float("inf")):
                dist[v] = d + L
                heapq.heappush(heap, (d + L, v))
    return dist


def check_graph(edges, commit_edge=COMMIT_EDGE):
    """Return a list of violated constraints (empty if the graph is valid)."""
    problems = []
    if any(int(L) != L or not 1 <= L <= 3 for L in edges.values()):
        problems.append("edge length outside 1..3")
    nodes = {n for e in edges for n in e}
    if not set(TERMINALS) <= nodes or commit_edge not in edges:
        return problems + ["missing terminal or commitment edge"]
    for t in TERMINALS:
        if sum(t in e for e in edges) != 1:
            problems.append(f"{t} must have exactly one edge")
    d_s = shortest(edges, SUPPLY)
    if ED not in d_s or ALT not in d_s:
        return problems + ["ED or ALT unreachable"]
    via = d_s.get(J3, float("inf")) + edges[commit_edge] + shortest(edges, J4).get(ED, float("inf"))
    if via != d_s[ED]:
        problems.append("commitment edge not on a shortest SUPPLY->ED route")
    if not 7 <= d_s[ED] <= 15:
        problems.append(f"SUPPLY->ED takes {d_s[ED]} steps, not 7..15")
    return problems


def generate_graph(n_nodes, seed, extra_edge_frac=0.3, max_tries=1000):
    """Random graph with n_nodes nodes (terminals included) that passes check_graph.

    The same (n_nodes, seed) always gives the same graph."""
    rng = np.random.default_rng([n_nodes, seed])
    L = lambda: int(rng.integers(1, 4))  # noqa: E731
    # Backbone SUPPLY - a.. - J3 = J4 - b.. - ED, with the commitment edge of length 3.
    for _ in range(max_tries):
        pre = [f"P{i}" for i in range(int(rng.integers(1, 4)))]
        post = [f"Q{i}" for i in range(int(rng.integers(0, 3)))]
        path = [SUPPLY, *pre, J3, J4, *post, ED]
        edges = {(a, b): (3 if (a, b) == COMMIT_EDGE else L()) for a, b in zip(path, path[1:])}
        if 7 <= sum(edges.values()) <= 15:
            break
    else:
        raise RuntimeError("could not build a backbone")
    # ALT hangs off a non-terminal backbone node before the commitment edge.
    edges[(str(rng.choice([*pre, J3])), ALT)] = L()
    interior = [n for n in path if n not in TERMINALS]
    # Corridor nodes, each attached to an existing non-terminal node.
    for i in range(n_nodes - len({n for e in edges for n in e})):
        node = f"C{i}"
        edges[(str(rng.choice(interior)), node)] = L()
        interior.append(node)
    # Extra edges between non-terminal nodes add cycles. Drop any edge that
    # breaks the rules, such as a shortcut around the commitment edge.
    target, added = int(extra_edge_frac * n_nodes), 0
    for _ in range(20 * target):
        if added == target:
            break
        a, b = (str(x) for x in rng.choice(interior, 2, replace=False))
        if (a, b) in edges or (b, a) in edges:
            continue
        edges[(a, b)] = L()
        if check_graph(edges):
            del edges[(a, b)]
        else:
            added += 1
    problems = check_graph(edges)
    if problems:
        raise RuntimeError(f"generated graph invalid: {problems}")
    return edges


def make_graph(size, graph_id):
    """The HospitalGraph for generate_graph(size, graph_id)."""
    return HospitalGraph(edges=generate_graph(size, graph_id), commit_edge=COMMIT_EDGE)
