"""E13: do the online solvers close the gap with matched time or a stronger rollout?

    python writeup/juli/online_budget_rollout.py tune-mdp     # c for the MDP rollout at 1,000 and 10,000 sims
    python writeup/juli/online_budget_rollout.py tune-timed   # POMCP and DESPOT settings under the time budget
    python writeup/juli/online_budget_rollout.py eval         # main grid, seeds 1000-1499
    python writeup/juli/online_budget_rollout.py report       # paired gaps to the exact planner

Design, fixed before any run (2026-12-11):

Context. The exact planner builds its table once per setting in setup_ms
(results/planner/setup_times.csv, 0.06-0.32 s) and then looks up each decision.
The committed online runs already use more time: POMCP at 10,000 simulations
about 0.44 s per decision, DESPOT about 0.25 s (100 trials) and 3.7 s (1,000).

(A) Time-matched. Every decision of POMCP and of DESPOT gets a wall-clock budget
    equal to the planner's WHOLE setup time for that setting (so an episode gets
    about as many times the planner's time as it has decisions). Search stops at
    the first simulation/trial that ends after the budget; the count is recorded.
    Settings are tuned under the same budget at default delay and reversal cost 10
    on seeds 0-199, same selection rule as the paper (highest mean reward):
      POMCP  c in {1, 3, 10, 30, 100, 300} x rollout in {to_ed, mdp}
      DESPOT lambda in {0, 0.01, 0.1, 1, 10} x default in {to_ed, mode_mdp}, K=500, xi=0.95
    Runs use 4 worker processes on a 10-core machine to limit contention; times
    still depend on load, so these runs are not bit-reproducible (stated).
(B) Stronger rollout. POMCP with rollout "mdp": from the sampled full state, take
    the best non-query action of the fully observed MDP (QMDP's q_mdp at the
    sampled z), i.e. the rollout knows the true status. c is tuned at 1,000 and at
    10,000 simulations over {1, 3, 10, 30, 100, 300} on seeds 0-199 (default, 10).
    Deterministic given the episode seed.
Evaluation: all 9 settings x seeds 1000-1499, same scenarios and per-episode
search seeds as the paper. Report: mean reward and the paired gap (policy minus
planner) with a 95% percentile bootstrap CI (2,000 resamples of the 500 seeds,
RNG seed 20261130, as in solver_table.py), next to the paper's committed solver
rows, plus the paired difference to the paper's POMCP at the same budget.
cs238/pomcp.py and cs238/despot.py are not changed; the variants are subclasses.
Writes writeup/juli/online_budget_rollout/.
"""

import csv
import json
import sys
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cs238.despot import DESPOTPolicy, _VNode  # noqa: E402
from cs238.pomcp import POMCPPolicy, _Node  # noqa: E402
from cs238.pomdp_baselines import QMDPPolicy  # noqa: E402
from cs238.simulator import QUERY, HospitalGraph, RewardConfig, make_scenario, run_episode  # noqa: E402
from experiments.common import (DELAY_PROFILES, EVALUATION_SEEDS, HORIZON,  # noqa: E402
                                REVERSAL_COSTS, TUNE_SEEDS, TimedPolicy, episode_row, summarize,
                                write_csv)

OUT = Path(__file__).resolve().parent / "online_budget_rollout"
GRAPH = HospitalGraph()
TUNE_C = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
TUNE_LAMBDA = (0.0, 0.01, 0.1, 1.0, 10.0)
MDP_BUDGETS = (1000, 10000)
TIMED_WORKERS, FIXED_WORKERS = 4, 8


def setup_seconds():
    with open(ROOT / "results/planner/setup_times.csv", newline="") as f:
        return {(r["delay_profile"], int(r["reversal_cost"])): float(r["setup_ms"]) / 1000
                for r in csv.DictReader(f)}


class MDPRolloutPOMCP(POMCPPolicy):
    """POMCP whose rollout follows the fully observed MDP at the sampled status."""

    def __init__(self, *args, rollout="mdp", **kw):
        if rollout == "mdp":
            super().__init__(*args, rollout="to_ed", **kw)
            self.rollout = "mdp"
            self.name = f"pomcp_mdp_{self.n_sims}"
        else:
            super().__init__(*args, rollout=rollout, **kw)

    def setup(self, graph):
        super().setup(graph)
        if self.rollout == "mdp":
            self.qmdp = QMDPPolicy(self.m.delay, self.R, self.H, self.m.T)
            self.qmdp.setup(graph)
            self._mdp_action = lru_cache(maxsize=None)(self._mdp_action_uncached)

    def _mdp_action_uncached(self, t, pos, z):
        best, best_q = None, -np.inf
        for a in self.legal(pos, None):
            if a.kind == QUERY:
                continue
            q = self.qmdp.q_mdp(t, pos, z, a)
            if q > best_q + 1e-9:
                best, best_q = a, q
        return best

    def _rollout(self, t, pos, z, pend):
        if self.rollout != "mdp":
            return super()._rollout(t, pos, z, pend)
        total = 0.0
        while True:
            pos, z, pend, _, r, done = self.step(t, pos, z, pend, self._mdp_action(t, pos, z))
            total += r
            t += 1
            if done:
                return total


class TimedPOMCP(MDPRolloutPOMCP):
    """POMCP that simulates until a wall-clock budget per decision is spent."""

    def __init__(self, *args, budget_s, **kw):
        super().__init__(*args, **kw)
        self.budget_s, self.sims = budget_s, []
        self.name = f"pomcp_timed_{self.rollout}"

    def search(self, t, pos, s, tau, tp):
        start, root, n = perf_counter(), _Node(), 0
        while n == 0 or perf_counter() - start < self.budget_s:
            z, pend = self.sample_root(t, s, tau, tp)
            self._simulate(root, t, pos, z, pend)
            n += 1
        self.sims.append(n)
        return root


class TimedDESPOT(DESPOTPolicy):
    """DESPOT that runs trials until a wall-clock budget per decision is spent.

    The root's scenarios and bounds are built inside the budget."""

    def __init__(self, *args, budget_s, **kw):
        super().__init__(*args, **kw)
        self.budget_s = budget_s
        self.name = f"despot_timed_{self.default}"

    def search(self, t, pos, s, tau, tp):
        start = perf_counter()
        self.U = self.rng.random((self.K, self.H + 1, 2))
        z, pj, pt = self.sample_root(t, s, tau, tp, self.K)
        self.Z = self._trajectories(t, z)
        self._ub_cache, self._lb_cache = {}, {}
        self.root = _VNode(t, pos, tp, np.arange(self.K), z, pj, pt, 1.0, None)
        self._init_bounds(self.root)
        n = 0
        while (perf_counter() - start < self.budget_s and
               self.root.upper - self.root.lower > 1e-6):
            self._backup(self._trial())
            n += 1
        self.trials.append(n)
        return self.root


def run_one(job):
    kind, profile, cost, seed, a, b, budget = job
    delay = DELAY_PROFILES[profile]
    rewards = RewardConfig(reversal_cost=cost)
    if kind == "pomcp_mdp":
        pol = MDPRolloutPOMCP(delay, rewards, HORIZON, n_sims=budget, c=a, rollout="mdp", seed=seed)
        extra = {"c": a, "rollout": "mdp", "n_sims": budget}
    elif kind == "pomcp_timed":
        pol = TimedPOMCP(delay, rewards, HORIZON, c=a, rollout=b, seed=seed, budget_s=budget)
        extra = {"c": a, "rollout": b, "budget_s": budget}
    else:
        pol = TimedDESPOT(delay, rewards, HORIZON, K=500, max_trials=10**9, lam=a, xi=0.95,
                          default=b, seed=seed, budget_s=budget)
        extra = {"lam": a, "default": b, "budget_s": budget}
    pol.setup(GRAPH)
    timed = TimedPolicy(pol)
    r = run_episode(timed, make_scenario(seed, HORIZON, delay_probs=delay), GRAPH, rewards)
    counts = pol.sims if kind == "pomcp_timed" else getattr(pol, "trials", None)
    if kind == "pomcp_mdp":
        counts = None
    if counts:
        extra |= {"mean_count": float(np.mean(counts)), "min_count": int(min(counts))}
    return episode_row(profile, cost, seed, r, timed, **extra)


def run(jobs, workers):
    with Pool(workers) as pool:
        return pool.map(run_one, jobs, chunksize=2)


def save(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    write_csv(OUT / name, rows, fields, extrasaction="ignore")


def best(path, keys):
    rows = list(csv.DictReader(open(path, newline="")))
    top = max(rows, key=lambda r: float(r["mean_reward"]))
    return tuple(top[k] for k in keys)


def tune_mdp():
    for n in MDP_BUDGETS:
        rows = run([("pomcp_mdp", "default", 10, s, c, None, n) for c in TUNE_C for s in TUNE_SEEDS],
                   FIXED_WORKERS)
        save(f"tune_pomcp_mdp_{n}_episodes.csv", rows)
        summ = summarize(rows, ["c"])
        save(f"tune_pomcp_mdp_{n}.csv", summ)
        for r in sorted(summ, key=lambda r: -r["mean_reward"]):
            print(n, r["c"], round(r["mean_reward"], 2), flush=True)


def tune_timed():
    budget = setup_seconds()[("default", 10)]
    rows = run([("pomcp_timed", "default", 10, s, c, ro, budget) for c in TUNE_C
                for ro in ("to_ed", "mdp") for s in TUNE_SEEDS], TIMED_WORKERS)
    save("tune_pomcp_timed_episodes.csv", rows)
    save("tune_pomcp_timed.csv", summarize(rows, ["rollout", "c"]))
    rows = run([("despot_timed", "default", 10, s, lam, d, budget) for lam in TUNE_LAMBDA
                for d in ("to_ed", "mode_mdp") for s in TUNE_SEEDS], TIMED_WORKERS)
    save("tune_despot_timed_episodes.csv", rows)
    save("tune_despot_timed.csv", summarize(rows, ["default", "lam"]))
    print("budget", budget, "s;", best(OUT / "tune_pomcp_timed.csv", ["rollout", "c"]),
          best(OUT / "tune_despot_timed.csv", ["default", "lam"]))


def evaluate(parts):
    cells = [(p, c) for p in DELAY_PROFILES for c in REVERSAL_COSTS]
    secs = setup_seconds()
    if "mdp" in parts:
        for n in MDP_BUDGETS:
            (c,) = best(OUT / f"tune_pomcp_mdp_{n}.csv", ["c"])
            rows = run([("pomcp_mdp", p, cost, s, float(c), None, n) for p, cost in cells
                        for s in EVALUATION_SEEDS], FIXED_WORKERS)
            save(f"eval_pomcp_mdp_{n}.csv", rows)
            print("eval mdp", n, "done", flush=True)
    if "timed" in parts:
        ro, c = best(OUT / "tune_pomcp_timed.csv", ["rollout", "c"])
        rows = run([("pomcp_timed", p, cost, s, float(c), ro, secs[(p, cost)]) for p, cost in cells
                    for s in EVALUATION_SEEDS], TIMED_WORKERS)
        save("eval_pomcp_timed.csv", rows)
        print("eval pomcp timed done", flush=True)
        d, lam = best(OUT / "tune_despot_timed.csv", ["default", "lam"])
        rows = run([("despot_timed", p, cost, s, float(lam), d, secs[(p, cost)]) for p, cost in cells
                    for s in EVALUATION_SEEDS], TIMED_WORKERS)
        save("eval_despot_timed.csv", rows)
        print("eval despot timed done", flush=True)


def report():
    seeds = list(EVALUATION_SEEDS)
    draws = np.random.default_rng(20261130).integers(len(seeds), size=(2000, len(seeds)))
    load = lambda p: list(csv.DictReader(open(p, newline="")))  # noqa: E731
    planner = {(r["delay_profile"], int(r["reversal_cost"]), int(r["seed"])): float(r["total_reward"])
               for r in load(ROOT / "results/planner/episodes.csv") if r["policy"] == "belief_planner"}
    rows = load(ROOT / "results/pomcp/episodes.csv") + load(ROOT / "results/despot/episodes.csv")
    for p in sorted(OUT.glob("eval_*.csv")):
        rows += [r | {"new": "1"} for r in load(p)]
    groups = {}
    for r in rows:
        groups.setdefault((r["delay_profile"], int(r["reversal_cost"]), r["policy"]), {})[int(r["seed"])] = r
    out = []
    for (p, cost, name), by in sorted(groups.items()):
        if sorted(by) != seeds:
            continue
        rew = np.array([float(by[s]["total_reward"]) for s in seeds])
        diff = rew - np.array([planner[(p, cost, s)] for s in seeds])
        lo, hi = np.quantile(diff[draws].mean(axis=1), (0.025, 0.975))
        ms = np.array([float(by[s]["decision_ms"]) for s in seeds])
        row = {"delay_profile": p, "reversal_cost": cost, "policy": name,
               "new": by[seeds[0]].get("new", "0"), "mean_reward": round(rew.mean(), 3),
               "gap": round(diff.mean(), 3), "gap_lo": round(lo, 3), "gap_hi": round(hi, 3),
               "s_per_episode": round(ms.mean() / 1000, 3)}
        if "mean_count" in by[seeds[0]]:
            row["mean_count"] = round(np.mean([float(by[s]["mean_count"]) for s in seeds]), 1)
        # paired difference to the paper's POMCP at the same simulation budget
        if name.startswith("pomcp_mdp_"):
            ref = groups.get((p, cost, "pomcp_to_ed_" + name.rsplit("_", 1)[1]))
            if ref and sorted(ref) == seeds:
                d = rew - np.array([float(ref[s]["total_reward"]) for s in seeds])
                a, b = np.quantile(d[draws].mean(axis=1), (0.025, 0.975))
                row |= {"vs_paper_pomcp": round(d.mean(), 3), "vs_lo": round(a, 3), "vs_hi": round(b, 3)}
        out.append(row)
    save("report.csv", out)
    for r in out:
        print(json.dumps(r))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "tune-mdp":
        tune_mdp()
    elif cmd == "tune-timed":
        tune_timed()
    elif cmd == "eval":
        evaluate(sys.argv[2:] or ["mdp", "timed"])
    elif cmd == "report":
        report()
