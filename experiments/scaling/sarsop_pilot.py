"""Solve and evaluate one 50-node graph with the pinned APPL build."""

import argparse
import csv
import hashlib
import json
import math
import re
import resource
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from cs238.belief_planner import BeliefPlanner
from cs238.request_model import DELAY_PROBS
from cs238.sarsop_baseline import FlatModel, SARSOPPolicy, parse_bounds
from cs238.simulator import RewardConfig, run_episode
from experiments.common import HORIZON, TimedPolicy, episode_row, write_csv
from experiments.run_sarsop import DISCOUNT
from experiments.scaling.run import DELAY_PROFILE, OUT as SCALING_OUT, REVERSAL_COST, SEEDS
from experiments.scaling.solvers import FIELDS, get_graph, get_scenario


class DiskBackedSARSOPPolicy(SARSOPPolicy):
    """Stream the policy and store its alphas by state for sparse belief scoring."""

    def __init__(self, model, policy_path, cache_path):
        self.model = model
        self.name = "sarsop_60s"
        width = len(model.states)
        batch_size = 128
        batch = np.empty((batch_size, width))
        count = 0
        for event, node in ET.iterparse(policy_path, events=("start", "end")):
            if event == "start" and node.tag == "AlphaVector":
                assert int(node.attrib["vectorLength"]) == width
                vectors = int(node.attrib["numVectors"])
                self.actions = np.empty(vectors, dtype=np.intp)
                self.alphas_by_state = np.lib.format.open_memmap(
                    cache_path, mode="w+", dtype=np.float64, shape=(width, vectors)
                )
            elif event == "end" and node.tag == "Vector":
                vec = np.fromstring(node.text, dtype=np.float64, sep=" ")
                assert len(vec) == width and np.all(np.isfinite(vec)), count
                action_index = int(node.attrib["action"])
                assert 0 <= action_index < len(model.actions), action_index
                self.actions[count] = action_index
                batch[count % batch_size] = vec
                count += 1
                if count % batch_size == 0:
                    self.alphas_by_state[:, count - batch_size:count] = batch.T
                node.clear()
        assert count == len(self.actions) and count > 0
        tail = count % batch_size
        if tail:
            self.alphas_by_state[:, count - tail:count] = batch[:tail].T
        self.alphas_by_state.flush()

    def act(self, obs, graph):
        report = obs.last_report
        pending = obs.pending_sample_time if obs.query_pending else None
        belief = self.model.belief(
            obs.t, obs.position, report.status, report.sample_time, pending,
            arrived_now=report.receive_time == obs.t,
        )
        support = np.flatnonzero(belief)
        scores = belief[support] @ self.alphas_by_state[support]
        best = self.actions[np.argmax(scores)]
        action = self.model.concrete(self.model.actions[best], obs.position)
        if action not in self.model.m.legal_actions(obs.position, pending):
            raise ValueError(f"Illegal policy action at step {obs.t}: {action}")
        return action


def git_blob(path):
    data = path.read_bytes()
    return hashlib.sha1(f"blob {len(data)}".encode() + b"\0" + data).hexdigest()


def solve(appl, export, policy, log):
    metadata_path = policy.parent / "solve-metadata.json"
    specification = {
        "nominal_solver_seconds": 60,
        "model_blob_sha1": git_blob(export),
        "solver_blob_sha1": git_blob(appl),
    }
    if policy.is_file() and metadata_path.is_file():
        saved = json.loads(metadata_path.read_text())
        if all(saved[key] == value for key, value in specification.items()):
            return saved
        raise ValueError("Saved policy provenance differs from this model or binary")

    temporary_policy = policy.with_suffix(".policy.partial")
    began = perf_counter()
    command = [str(appl), str(export), "--timeout", "60", "-o", str(temporary_policy)]
    print("Starting APPL for graph 50/0 (60-second solver limit)", flush=True)
    with log.open("w") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    wall_seconds = perf_counter() - began
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    solver_log = log.read_text()
    if result.returncode != 0 or not temporary_policy.is_file() or temporary_policy.stat().st_size == 0:
        raise RuntimeError(f"APPL did not save a policy (exit {result.returncode}). See {log}")
    solver_seconds, lower, upper = parse_bounds(solver_log)
    end_reason = re.search(r"SARSOP finishing[^\n]*\n\s*([^\n]+)", solver_log)
    reason = end_reason.group(1).strip() if end_reason else None
    if re.search(r"bad_alloc|out of memory|memory limit reached", solver_log, re.I):
        reason = "memory limit or allocation failure reported"
    metadata = specification | {
        "solver_reported_seconds": solver_seconds,
        "solve_wall_seconds": wall_seconds,
        "peak_solver_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
        "solver_return_code": result.returncode,
        "solver_stop_reason": reason,
        "discounted_solver_bounds": [lower, upper],
    }
    temporary_policy.replace(policy)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"APPL wrote {policy.stat().st_size:,} bytes in {wall_seconds:.2f}s wall time", flush=True)
    return metadata


def run_pilot(appl, work, cache_path):
    graph_size, graph_id = 50, 0
    seeds = SEEDS
    rewards = RewardConfig(reversal_cost=REVERSAL_COST)
    graph = get_graph(graph_size, graph_id)
    began = perf_counter()
    model = FlatModel(graph, DELAY_PROBS, rewards, HORIZON, move_labels="neighbors")
    export = work / "hospital-50-g0.pomdp"
    model.write_pomdp(export, discount=DISCOUNT)
    export_seconds = perf_counter() - began
    print(f"Exported {len(model.states):,} states and {len(model.actions)} actions", flush=True)
    saved_policy = work / "hospital-50-g0.policy"
    solver = solve(appl, export, saved_policy, work / "hospital-solver.log")
    lower, upper = solver["discounted_solver_bounds"]
    exact = BeliefPlanner(DELAY_PROBS, rewards, HORIZON, discount=DISCOUNT).setup(graph)
    # APPL renders the progress table with six significant decimal digits.
    lo_roundoff = 0.5 * 10 ** (math.floor(math.log10(abs(lower))) - 5) if lower else 0.0
    hi_roundoff = 0.5 * 10 ** (math.floor(math.log10(abs(upper))) - 5) if upper else 0.0
    assert lower - lo_roundoff <= exact <= upper + hi_roundoff, (lower, exact, upper)
    start = perf_counter()
    policy = DiskBackedSARSOPPolicy(model, saved_policy, cache_path)
    load_seconds = perf_counter() - start
    root_value = float(np.max(policy.alphas_by_state[model.index[model.start]]))
    assert math.isclose(root_value, lower, abs_tol=0.001), (root_value, lower)
    timed = TimedPolicy(policy)
    print(f"Indexed {len(policy.actions)} alpha vectors in {load_seconds:.2f} seconds", flush=True)

    reference = SCALING_OUT / "episodes.csv"
    exact_rows = {}
    with reference.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if (row["graph_size"], row["graph_id"], row["policy"]) != ("50", "0", "belief_planner"):
                continue
            seed = int(row["seed"])
            assert seed not in exact_rows
            exact_rows[seed] = row
    assert set(exact_rows) == set(seeds)

    rows, pairs = [], []
    for seed in seeds:
        sim = run_episode(timed, get_scenario(seed), graph, rewards)
        row = episode_row(DELAY_PROFILE, REVERSAL_COST, seed, sim, timed,
                          graph_size=graph_size, graph_id=graph_id)
        baseline = exact_rows[seed]
        assert row["delay_profile"] == baseline["delay_profile"] == DELAY_PROFILE
        assert int(row["reversal_cost"]) == int(baseline["reversal_cost"]) == REVERSAL_COST
        rows.append(row)
        exact_reward = float(baseline["total_reward"])
        pairs.append({
            "seed": seed,
            "sarsop_reward": row["total_reward"],
            "exact_reward": exact_reward,
            "sarsop_minus_exact_reward": row["total_reward"] - exact_reward,
            "sarsop_success": row["success"],
            "exact_success": int(baseline["success"]),
        })
    differences = np.array([pair["sarsop_minus_exact_reward"] for pair in pairs])
    rng = np.random.default_rng(20261203)
    draws = rng.integers(len(pairs), size=(2000, len(pairs)))
    ci = np.quantile(differences[draws].mean(axis=1), (0.025, 0.975)).tolist()

    summary = {
        "graph_size": graph_size,
        "graph_id": graph_id,
        "delay_profile": DELAY_PROFILE,
        "reversal_cost": REVERSAL_COST,
        "horizon": HORIZON,
        "solver_discount": DISCOUNT,
        "rollout_discount": 1,
        "exact_episodes_blob_sha1": git_blob(reference),
        **solver,
        "export_seconds": export_seconds,
        "export_file_bytes": export.stat().st_size,
        "policy_load_seconds": load_seconds,
        "policy_scoring": "float64 sparse-belief dot products against disk-backed alpha vectors",
        "policy_file_bytes": saved_policy.stat().st_size,
        "states": len(model.states),
        "actions": len(model.actions),
        "alpha_vectors": len(policy.actions),
        "discounted_exact_value": exact,
        "bounds_contain_exact_at_printed_precision": True,
        "discounted_policy_value_at_root": root_value,
        "matched_episodes": len(rows),
        "first_seed": seeds.start,
        "last_seed": seeds.stop - 1,
        "sarsop_undiscounted_mean": float(np.mean([p["sarsop_reward"] for p in pairs])),
        "exact_undiscounted_mean": float(np.mean([p["exact_reward"] for p in pairs])),
        "paired_mean_reward_gap": float(np.mean(differences)),
        "paired_reward_gap_ci95": ci,
        "equal_episode_rewards": int(np.sum(differences == 0)),
        "sarsop_correct_deliveries": sum(p["sarsop_success"] for p in pairs),
        "exact_correct_deliveries": sum(p["exact_success"] for p in pairs),
        "sarsop_decision_ms_per_episode": float(np.mean([r["decision_ms"] for r in rows])),
    }
    write_csv(work / "sarsop_60s_graph50_g0_episodes.csv", rows, FIELDS)
    write_csv(work / "sarsop_60s_graph50_g0_paired.csv", pairs, list(pairs[0]))
    (work / "pilot-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path, help="path to the APPL pomdpsol executable")
    parser.add_argument("--work-dir", type=Path, required=True,
                        help="directory for the exported model, policy, and results")
    args = parser.parse_args()
    solver = args.solver.resolve(strict=True)
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=work, prefix="policy-index-") as temp:
        run_pilot(solver, work, Path(temp) / "alphas-transposed.npy")


if __name__ == "__main__":
    main()
