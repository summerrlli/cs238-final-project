"""Settings and helpers shared by every experiment runner.

Main grid: 3 delay profiles x 3 reversal costs x seeds 1000-1499.
Smoke runs use seeds 0-19 and tuning uses seeds 0-199.
Neither overlaps the evaluation seeds.
"""

import csv
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from cs238.request_model import DELAY_PROBS

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

HORIZON = 20
EVALUATION_SEEDS = range(1000, 1500)
SMOKE_SEEDS = range(20)
TUNE_SEEDS = range(200)
DELAY_PROFILES = {"immediate": {0: 1.0}, "default": DELAY_PROBS, "fixed_3": {3: 1.0}}
REVERSAL_COSTS = (0, 10, 20)
INFO_AGE_THRESHOLD = 3
BOOTSTRAP_SEED = 20261130
BOOTSTRAP_DRAWS = 2000
EPISODE_FIELDS = (
    "delay_profile", "reversal_cost", "seed", "policy", "outcome", "total_reward",
    "travel_steps", "query_count", "reversals", "success", "incorrect_delivery",
    "unnecessary_travel_after_invalid", "episode_steps", "decision_ms",
)


class TimedPolicy:
    """Wrap a policy and add up the time spent in act() over one episode."""

    def __init__(self, policy):
        self.policy, self.name = policy, policy.name

    def reset(self):
        self.policy.reset()
        self.decision_ns = 0

    def act(self, obs, graph):
        start = perf_counter_ns()
        action = self.policy.act(obs, graph)
        self.decision_ns += perf_counter_ns() - start
        return action


def episode_row(profile, cost, seed, result, timed, name=None, **extra):
    """Build one row: the EPISODE_FIELDS columns, then any extra columns."""
    return {
        "delay_profile": profile, "reversal_cost": cost, "seed": seed,
        "policy": name or timed.name, "outcome": result.outcome,
        "total_reward": result.total_reward, "travel_steps": result.travel_steps,
        "query_count": result.query_count, "reversals": result.reversals,
        "success": int(result.success), "incorrect_delivery": int(result.incorrect_delivery),
        "unnecessary_travel_after_invalid": result.unnecessary_travel_after_invalid,
        "episode_steps": result.steps, "decision_ms": timed.decision_ns / 1e6,
    } | extra


def write_csv(path, rows, fields=None, extrasaction="raise"):
    """Write rows to a CSV. By default the columns are the first row's keys."""
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]), extrasaction=extrasaction)
        writer.writeheader()
        writer.writerows(rows)


def mean_ci(values):
    """Return (mean, low, high) with a normal-approximation 95% interval."""
    values = np.asarray(values, dtype=float)
    se = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0.0
    return values.mean(), values.mean() - 1.96 * se, values.mean() + 1.96 * se


def summarize(rows, keys):
    """Per-group reward with a 95% interval, delivery rate, queries and decision time."""
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for key, sel in groups.items():
        mean, low, high = mean_ci([r["total_reward"] for r in sel])
        out.append(dict(zip(keys, key)) | {
            "episodes": len(sel), "mean_reward": mean,
            "reward_ci_low": low, "reward_ci_high": high,
            "correct_delivery_rate": np.mean([r["success"] for r in sel]),
            "queries": np.mean([r["query_count"] for r in sel]),
            "decision_ms_per_episode": np.mean([r["decision_ms"] for r in sel]),
        })
    return out


def bootstrap_draws(n):
    """Seed indices for the paired bootstrap. Every cell with n seeds reuses them."""
    return np.random.default_rng(BOOTSTRAP_SEED).integers(n, size=(BOOTSTRAP_DRAWS, n))
