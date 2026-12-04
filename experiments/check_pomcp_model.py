"""Check the POMCP model against the simulator and the analytic root belief.

Run from the repository root with `python -m experiments.check_pomcp_model`.
This check does no tree search.
"""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

import numpy as np

from cs238.pomcp import POMCPPolicy
from cs238.request_model import ACT, INV, RED, T_Z
from cs238.simulator import (
    ALT, ED, J1, J2, J3, J4, MOVE, QUERY, SUPPLY, WAIT, Action,
    DeliveryEnv, HospitalGraph, RewardConfig, Scenario,
)
from experiments.common import DELAY_PROFILES, HORIZON, REVERSAL_COSTS


class FixedDraws:
    """Let the production model draw from a deterministic list of uniforms."""

    def __init__(self, *uniforms):
        self.draws = iter(uniforms)

    def random(self):
        return next(self.draws)

    def assert_exhausted(self):
        assert next(self.draws, None) is None, "Model skipped a prescribed draw"


def quantiles(probabilities, *, check_boundaries=False):
    """Yield an interior draw per branch and probes just inside each edge."""
    left = 0.0
    for value, mass in probabilities:
        right = left + mass
        if mass > 0:
            yield value, left + mass / 2
            if check_boundaries:
                offset = min(1e-10, mass / 4)
                yield value, left + offset
                yield value, right - offset
        left = right


def midpoint(probabilities, selected):
    return dict(quantiles(probabilities))[selected]


def check_roots(graph, delays):
    policy = POMCPPolicy(delays)
    policy.setup(graph)
    # The reference is built by propagating the three point masses one step
    # at a time, and conditioning on the reply remaining in the channel.
    forward = [np.eye(3)]
    for _ in range(HORIZON):
        forward.append(forward[-1] @ T_Z)
    histories, draws = 0, 0
    minimum_delay = min(delays)
    for t in range(HORIZON):
        for tau in range(t + 1):
            earliest_report = tau + minimum_delay if tau else 0
            if earliest_report > t:
                continue
            for s in range(3):
                if tau == 0 and s != ACT:
                    continue
                candidates = [(None, ())]
                for tp in range(earliest_report + 1, t + 1):
                    weights = [(d, p) for d, p in sorted(delays.items()) if d > t - tp]
                    tail = sum(p for _, p in weights)
                    if tail:
                        candidates.append((tp, [(d, p / tail) for d, p in weights]))
                for tp, conditional_delays in candidates:
                    histories += 1
                    if tp is None:
                        branches = (
                            ((z, None), (u,))
                            for z, u in quantiles(enumerate(forward[t - tau][s]),
                                                  check_boundaries=True)
                        )
                    else:
                        branches = (
                            ((z, (j, tp + d)), (uj, uz, ud))
                            for j, uj in quantiles(enumerate(forward[tp - tau][s]),
                                                   check_boundaries=True)
                            for z, uz in quantiles(enumerate(forward[t - tp][j]),
                                                   check_boundaries=True)
                            for d, ud in quantiles(conditional_delays, check_boundaries=True)
                        )
                    for expected, uniforms in branches:
                        policy.rng = FixedDraws(*uniforms)
                        actual = policy.sample_root(t, s, tau, tp)
                        assert actual == expected, (t, s, tau, tp, expected, actual)
                        policy.rng.assert_exhausted()
                        draws += 1
    return {"belief_histories": histories, "quantile_probes": draws}


def scripts():
    def movement(*nodes):
        return [Action(MOVE, n) for n in nodes]

    query, wait = Action(QUERY), Action(WAIT)
    ed = movement(J1, J2, J3, J4, J4, J4, ED)
    return {
        "go_to_ed": ed,
        "query_then_go_to_ed": [query] + ed,
        "two_queries_then_go_to_alt": [query, wait, wait, wait, query] + movement(J1, J2, ALT, ALT),
        "return_to_supply": [query] + movement(J1, SUPPLY),
        "reverse_mid_edge": movement(J1, J2, J3, J4, J4) + [query] + movement(J3, J3, J2, ALT, ALT),
        "reverse_at_end": movement(J1, J2, J3, J4, J4, J4, J3, J3, J3, J2, ALT, ALT),
        "arrival_on_deadline": [wait] * (HORIZON - len(ed)) + ed,
        "query_on_deadline": [wait] * (HORIZON - 1) + [query],
    }


def pending(env):
    report = env.channel.pending
    return None if report is None else (report.status, report.receive_time)


def check_replay(graph, delays):
    status_paths = (
        (ACT,) * (HORIZON + 1),
        (ACT,) + (RED,) * HORIZON,
        (ACT,) + (INV,) * HORIZON,
        (ACT, RED, RED) + (INV,) * (HORIZON - 2),
    )
    episode_count, step_count = 0, 0
    outcomes, arrived_delays = Counter(), Counter()
    reversals, stale_reports = 0, 0
    support = sorted(delays)
    action_scripts = scripts()
    for cost, late in product(REVERSAL_COSTS, (0.0, 2.0)):
        rewards = RewardConfig(reversal_cost=cost, lateness_cost=late)
        policy = POMCPPolicy(delays, rewards)
        policy.setup(graph)
        for script, path, delay in product(action_scripts.values(), status_paths, support):
            # Shift the second query's delay to vary both queries' receipt times.
            delay2 = support[(support.index(delay) + 1) % len(support)]
            env = DeliveryEnv(Scenario(path, (delay, delay2)), graph, rewards)
            for action in script:
                legal = {Action(WAIT)}
                pos = env.position
                targets = graph.adj[pos.u] if pos.at_node else (pos.u, pos.v)
                legal.update(Action(MOVE, target) for target in targets)
                if pending(env) is None:
                    legal.add(Action(QUERY))
                assert action in legal
                assert set(policy.legal(pos, pending(env))) == legal
                u = midpoint(enumerate(T_Z[env.true_status]), path[env.t + 1])
                uniforms = [u]
                if action.kind == QUERY:
                    uniforms.append(midpoint(sorted(delays.items()), env.scn.delays[env.queries_sent]))
                policy.rng = FixedDraws(*uniforms)
                actual = policy.step(env.t, pos, env.true_status, pending(env), action)
                observation, reward, done = env.step(action)
                report = observation.last_report
                received = report.status if report.receive_time == observation.t else None
                expected = (env.position, env.true_status, pending(env), received, reward, done)
                assert actual == expected, (env.t, action, actual, expected)
                policy.rng.assert_exhausted()
                if received is not None:
                    arrived_delays[report.receive_time - report.sample_time] += 1
                    stale_reports += received != env.true_status
                step_count += 1
            assert env.done, "Script must reach an arrival or the deadline"
            episode_count += 1
            outcomes[env.outcome] += 1
            reversals += env.reversals
    return {"scripted_replays": episode_count, "paired_steps": step_count,
            "outcomes": dict(outcomes), "reversals": reversals,
            "reports_by_delay": dict(arrived_delays), "reports_with_changed_status": stale_reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    graph = HospitalGraph()
    summary = {
        profile: check_roots(graph, delays) | check_replay(graph, delays)
        for profile, delays in DELAY_PROFILES.items()
    }
    report = json.dumps(summary, indent=2) + "\n"
    if args.output:
        args.output.write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
