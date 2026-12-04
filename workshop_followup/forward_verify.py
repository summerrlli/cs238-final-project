"""Independent exact timing verification via two forward time expansions."""

from functools import lru_cache

import numpy as np

from request_model import ACT, INV, T_Z
from simulator import ALT, EDGES, J2, J4, WAIT, DeliveryEnv, HospitalGraph, Position
from simulator import RewardConfig, Scenario


DELAY_A = {0: 0.5, 5: 0.5}
DELAY_B = {0: 0.5, 3: 0.25, 7: 0.25}


def update_max(table, key, value):
    if value > table.get(key, -np.inf):
        table[key] = value


def solve(graph, law, horizon=20, start=2, pos=Position(J2), status=ACT, sample=0):
    rewards = RewardConfig(reversal_cost=10, query_cost=5, lateness_cost=4)
    simulator = DeliveryEnv(Scenario((ACT,) * (horizon + 1), (0,) * horizon), graph, rewards)
    powers = [np.linalg.matrix_power(T_Z, age) for age in range(horizon + 1)]
    beliefs = [powers[t - sample][status] if t >= sample else None for t in range(horizon + 1)]
    terminal_values = {
        node: np.array([simulator._terminal_reward(simulator._arrival_outcome(node, s)) for s in range(3)])
        for node in graph.terminals
    }

    @lru_cache(None)
    def moves(position):
        simulator.position = position
        targets = graph.neighbors(position.u) if position.at_node else (position.u, position.v)
        choices = [(WAIT, position, -rewards.wait_cost, False)]
        for target in targets:
            new_position, reversed_edge = simulator._advance(target)
            cost = rewards.move_cost + (rewards.reversal_cost if reversed_edge else 0)
            terminal = new_position.at_node and new_position.u in graph.terminals
            choices.append((f"MOVE({target})", new_position, -cost, terminal))
        return choices

    def immediate(value, node, belief, terminal, time_next):
        value -= rewards.lateness_cost * (1 - belief[INV])
        if terminal:
            return value + float(belief @ terminal_values[node.u]), True
        if time_next == horizon:
            return value + rewards.timeout, True
        return value, False

    @lru_cache(None)
    def known_without_queries(time, position, report_status, report_time):
        # Standard routing once the only requested report is visible.
        time_next = time + 1
        belief = powers[time_next - report_time][report_status]
        values = []
        for _, nxt, cost, terminal in moves(position):
            reward, ended = immediate(cost, nxt, belief, terminal, time_next)
            values.append(reward if ended else reward + known_without_queries(
                time_next, nxt, report_status, report_time
            ))
        return max(values)

    @lru_cache(None)
    def query_value(time, position):
        # Forward time expansion along the only unresolved history: no reply yet.
        # A path's score carries unconditional reward from all resolved branches.
        sample_time = time + 1
        initial = -rewards.query_cost - rewards.lateness_cost * (1 - beliefs[sample_time][INV])
        if sample_time == horizon:
            return initial + rewards.timeout
        frontier = {position: initial}
        best = -np.inf
        for k in range(sample_time, horizon):
            age = k - sample_time
            arrives = law.get(age, 0.0)
            survives = sum(prob for delay, prob in law.items() if delay > age)
            next_frontier = {}
            for state, earlier in frontier.items():
                score = earlier
                if arrives:
                    score += arrives * sum(
                        beliefs[sample_time][report] * known_without_queries(k, state, report, sample_time)
                        for report in range(3)
                    )
                if not survives:
                    best = max(best, score)
                    continue
                for _, nxt, cost, terminal in moves(state):
                    reward, ended = immediate(cost, nxt, beliefs[k + 1], terminal, k + 1)
                    remaining = score + survives * reward
                    if ended:
                        best = max(best, remaining)
                    else:
                        update_max(next_frontier, nxt, remaining)
            frontier = next_frontier
        return best

    def later_value(time, first_move):
        # Before the first query, no observations arrive. For every possible
        # query time and location, keep the most valuable non-query prefix.
        _, nxt, cost, terminal = first_move
        initial, ended = immediate(cost, nxt, beliefs[time + 1], terminal, time + 1)
        if ended:
            return initial
        frontier = {nxt: initial}
        best = -np.inf
        for k in range(time + 1, horizon):
            next_frontier = {}
            for state, earlier in frontier.items():
                best = max(best, earlier + query_value(k, state))
                for _, nxt, cost, terminal in moves(state):
                    reward, ended = immediate(cost, nxt, beliefs[k + 1], terminal, k + 1)
                    value = earlier + reward
                    if ended:
                        best = max(best, value)
                    else:
                        update_max(next_frontier, nxt, value)
            frontier = next_frontier
        return best

    q_values = {action[0]: later_value(start, action) for action in moves(pos)}
    q_values["QUERY"] = query_value(start, pos)
    return q_values


if __name__ == "__main__":
    print("geometry, law, action values, query minus best non-query")
    for detour in [True, False]:
        edges = EDGES if detour else {edge: length for edge, length in EDGES.items() if edge != (J4, ALT)}
        graph = HospitalGraph(edges=edges)
        for name, law in [("A", DELAY_A), ("B", DELAY_B)]:
            values = solve(graph, law)
            print(detour, name, values, values["QUERY"] - max(q for a, q in values.items() if a != "QUERY"))
