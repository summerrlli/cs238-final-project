"""Repeat the main solver comparison with APPL on the shared confirmation scenarios."""

import argparse
import json
import math
import re
import subprocess
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

from belief_planner import BeliefPlanner
from request_model import ACT, StatusReport
from run_planner_benchmark import DELAY_PROFILES, EPISODE_FIELDS, HORIZON, TimedPolicy
from run_pomcp import write_csv
from run_pomcp_confirmation import GRAPH, REVERSAL, SEEDS
from run_sarsop import DISCOUNT
from sarsop_baseline import END, NONE, STATUS, FlatModel, SARSOPPolicy, parse_bounds
from scaling.sarsop_pilot import git_blob
from scaling.solvers import episode_row
from simulator import QUERY, Observation, RewardConfig, make_scenario, run_episode

SEARCH_SECONDS = 60
FLOAT = r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?"


def roundoff(value):
    """Half a unit in the last of APPL's six printed significant digits."""
    return 0.5 * 10 ** (math.floor(math.log10(abs(value))) - 5) if value else 0.0


def solve(appl, model, profile, work):
    model_path = work / f"{profile}.pomdp"
    policy_path = work / f"{profile}.policy"
    cache = work / f"{profile}-solve.json"
    log_path = work / f"{profile}.log"
    export_started = perf_counter()
    model.write_pomdp(model_path, discount=DISCOUNT)
    export_seconds = perf_counter() - export_started
    provenance = {"nominal_search_seconds": SEARCH_SECONDS,
                  "model_blob_sha1": git_blob(model_path), "solver_blob_sha1": git_blob(appl)}
    if cache.is_file() and policy_path.is_file():
        metadata = json.loads(cache.read_text())
        if any(metadata[key] != value for key, value in provenance.items()):
            raise ValueError(f"The cached {profile} solve has different provenance")
        return policy_path, metadata | {"model_export_seconds": export_seconds}

    print(f"Solving {profile} with a {SEARCH_SECONDS}s search cap", flush=True)
    start = perf_counter()
    temporary_path = policy_path.with_suffix(".policy.partial")
    with log_path.open("w") as stream:
        subprocess.run([str(appl), str(model_path), "--timeout", str(SEARCH_SECONDS),
                        "-o", str(temporary_path)], check=True, stdout=stream,
                       stderr=subprocess.STDOUT)
    wall_seconds = perf_counter() - start
    if not temporary_path.is_file() or temporary_path.stat().st_size == 0:
        raise ValueError(f"Missing policy for {profile}; see {log_path}")
    log = log_path.read_text()
    solver_seconds, lower, upper = parse_bounds(log)
    finish = re.search(r"SARSOP finishing \.\.\.\s*\n\s*([^\n]+)", log)
    model_load = re.search(rf"loading time\s*:\s*({FLOAT})s", log)
    metadata = provenance | {
        "stop_reason": finish[1].strip() if finish else "unreported",
        "model_load_seconds": float(model_load[1]) if model_load else None,
        "solver_time_including_final_prune_seconds": solver_seconds,
        "solve_wall_seconds": wall_seconds,
        "policy_file_bytes": temporary_path.stat().st_size,
        "discounted_lower_bound": lower,
        "discounted_upper_bound": upper,
    }
    temporary_path.replace(policy_path)
    cache.write_text(json.dumps(metadata, indent=2) + "\n")
    return policy_path, metadata | {"model_export_seconds": export_seconds}


def propagate_policy(model, policy):
    """Evaluate the saved alpha policy by summing over its reachable trajectories."""
    @lru_cache(maxsize=None)
    def choose(t, position, status, sample, received, pending):
        report = StatusReport(status, sample, received)
        belief = model.m.belief(status, sample, t)
        obs = Observation(t, position, belief, report, pending is not None, pending,
                          last_query_step=None, queries_sent=0)
        action = policy.act(obs, GRAPH)
        if action not in model.m.legal_actions(position, pending):
            raise ValueError(f"SARSOP policy chose an illegal action at t={t}: {action}")
        return action

    dist = {(model.start, ACT, 0, 0, None): 1.0}
    terminal = undiscounted = discounted = 0.0
    while dist:
        next_dist = defaultdict(float)
        for (state, status, sample, received, pending), mass in dist.items():
            t, position = state[:2]
            action = choose(t, position, status, sample, received, pending)
            pending_after = t + 1 if action.kind == QUERY else pending
            for probability, successor, reward in model.outcomes(state, action):
                weight = mass * probability
                if weight <= 0:
                    continue
                discounted += weight * DISCOUNT ** t * reward
                undiscounted += weight * reward
                if successor == END:
                    terminal += weight
                    continue
                report = model.observation(successor)
                history = ((status, sample, received, pending_after) if report == NONE else
                           (STATUS.index(report), pending_after, t + 1, None))
                next_dist[(successor,) + history] += weight
        dist = next_dist
    if not math.isclose(terminal, 1.0, abs_tol=1e-10):
        raise ValueError(f"SARSOP policy terminal probability sums to {terminal}")
    return {"reachable_policy_observations": choose.cache_info().currsize,
            "policy_terminal_probability": terminal,
            "discounted_policy_expected_value": discounted,
            "undiscounted_policy_expected_value": undiscounted}


def evaluate(appl, profile, output):
    delays = DELAY_PROFILES[profile]
    rewards = RewardConfig(reversal_cost=REVERSAL)
    model = FlatModel(GRAPH, delays, rewards, HORIZON)
    path, solve_info = solve(appl, model, profile, output)
    exact = BeliefPlanner(delays, rewards, HORIZON, discount=DISCOUNT).setup(GRAPH)
    lo, hi = (solve_info[field] for field in ("discounted_lower_bound", "discounted_upper_bound"))
    if not lo - roundoff(lo) <= exact <= hi + roundoff(hi):
        raise ValueError(f"{profile}: exact value {exact} outside [{lo}, {hi}] at printed precision")
    start = perf_counter()
    policy = SARSOPPolicy(model, path, name="sarsop_60s")
    load_seconds = perf_counter() - start
    root = float(np.max(policy.alphas[:, model.index[model.start]]))
    if not math.isclose(root, lo, abs_tol=1e-3):
        raise ValueError(f"{profile}: saved policy root {root} differs from lower bound {lo}")
    policy_value = propagate_policy(model, policy)
    exact_undiscounted = BeliefPlanner(delays, rewards, HORIZON).setup(GRAPH)
    if not root - 1e-3 <= policy_value["discounted_policy_expected_value"] <= exact + 1e-8:
        raise ValueError(f"{profile}: propagated value disagrees with the bounds")
    if policy_value["undiscounted_policy_expected_value"] > exact_undiscounted + 1e-8:
        raise ValueError(f"{profile}: propagated undiscounted value exceeds the exact optimum")
    timed = TimedPolicy(policy)
    rows = []
    for seed in SEEDS:
        episode = run_episode(timed, make_scenario(seed, HORIZON, delay_probs=delays), GRAPH, rewards)
        row = episode_row(timed.name, episode, timed, 7, 0, seed)
        rows.append({**row, "delay_profile": profile, "reversal_cost": REVERSAL})
    info = {"delay_profile": profile, **solve_info, "discounted_exact_value": exact,
            "undiscounted_exact_value": exact_undiscounted, **policy_value,
            "discounted_policy_root_value": root, "states": len(model.states),
            "actions": len(model.actions), "alpha_vectors": len(policy.actions),
            "policy_load_seconds": load_seconds}
    return rows, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sarsop-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    appl = args.sarsop_bin.resolve(strict=True)
    episodes, metadata = [], []
    for profile in DELAY_PROFILES:
        rows, info = evaluate(appl, profile, output)
        episodes.extend(rows)
        metadata.append(info)
    write_csv(output / "sarsop_60_episodes.csv", episodes, EPISODE_FIELDS)
    (output / "sarsop_solve_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
