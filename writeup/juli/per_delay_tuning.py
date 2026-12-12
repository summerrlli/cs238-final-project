"""Do POMCP and DESPOT improve if tuned at each delay profile instead of only the default?

    python writeup/juli/per_delay_tuning.py tune      # tuning on seeds 0-199
    python writeup/juli/per_delay_tuning.py eval      # evaluate changed settings on seeds 1000-1499
    python writeup/juli/per_delay_tuning.py report    # compare with the committed results

Design, fixed before any result was seen.

The paper tunes each solver budget once, at the default delay and reversal cost
10 (seeds 0-199), and applies that setting everywhere. Here each budget is
also tuned at the immediate and fixed-3 profiles, with reversal cost 10 and the
same tuning seeds, and the same selection rule (highest mean tuning reward):
  POMCP   budgets 100, 1,000, 10,000 simulations;
          c in {1, 3, 10, 30, 100, 300} x rollout in {random, to_ed}
          (12 configurations; the paper's 10,000 tuning also tried c=160).
  DESPOT  budgets 100 and 1,000 explorations; K=500, xi=0.95;
          lambda in {0, 0.01, 0.1, 1, 10} x default in {to_ed, mode_mdp}.
Episodes come from the runners' own run_one (same model, seeds, search seeds).

Evaluation: for each (profile, solver, budget) whose selected setting differs
from the paper's, run the new setting on seeds 1000-1499 in that profile's
cells (POMCP and DESPOT-100: reversal costs 0, 10, 20; DESPOT-1,000: 10 only,
as in the paper). An unchanged setting gives identical episodes, since every
run is seeded, so its committed results stand. Report the paired gap to the
exact planner (shared bootstrap draws) next to the paper's, and the paired
difference tuned minus paper setting on the same seeds.

Outputs in writeup/juli/per_delay_tuning/ (resumable .jsonl checkpoints, CSVs).
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments import run_despot, run_pomcp  # noqa: E402
from experiments.checkpoint import load_rows, run_resumable  # noqa: E402
from experiments.common import (EVALUATION_SEEDS, REVERSAL_COSTS, TUNE_SEEDS,  # noqa: E402
                                bootstrap_draws)

OUT = HERE / "per_delay_tuning"
PROFILES = ("immediate", "fixed_3")
POMCP_C = run_pomcp.TUNE_C
POMCP_ROLLOUTS = run_pomcp.ROLLOUTS
POMCP_BUDGETS = (100, 1000, 10000)
DESPOT_LAMBDA = run_despot.TUNE_LAMBDA
DESPOT_DEFAULTS = run_despot.DEFAULTS
DESPOT_BUDGETS = (100, 1000)


def pomcp_key(j):
    return (j[0], j[1], j[2], j[3], j[4], j[5])


def pomcp_row_key(r):
    return (r["delay_profile"], int(r["reversal_cost"]), int(r["seed"]), int(r["n_sims"]),
            float(r["c"]), r["rollout"])


def despot_key(j):
    return (j[0], j[1], j[2], j[3], j[4], j[5])


def despot_row_key(r):
    return (r["delay_profile"], int(r["reversal_cost"]), int(r["seed"]), int(r["max_trials"]),
            float(r["lam"]), r["default"])


def pomcp_jobs(profile, budget, seeds, costs, configs):
    return [(profile, cost, s, budget, c, ro) for c, ro in configs for cost in costs for s in seeds]


def despot_jobs(profile, budget, seeds, costs, configs):
    return [(profile, cost, s, budget, lam, d) for lam, d in configs for cost in costs for s in seeds]


def run(kind, jobs, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fn, jk, rk = ((run_pomcp.run_one, pomcp_key, pomcp_row_key) if kind == "pomcp"
                  else (run_despot.run_one, despot_key, despot_row_key))
    return run_resumable(fn, jobs, job_key=jk, row_key=rk, path=OUT / f"{name}.jsonl", workers=8)


def best(rows, keyf):
    groups = defaultdict(list)
    for r in rows:
        groups[keyf(r)].append(float(r["total_reward"]))
    means = {k: np.mean(v) for k, v in groups.items()}
    return max(means, key=means.get), means


def tuned(profile):
    """Selected (solver, budget) -> setting for this profile, from its tuning checkpoints."""
    sel = {}
    for b in POMCP_BUDGETS:
        rows = load_rows(OUT / f"tune_pomcp_{profile}_{b}.jsonl")
        sel[("pomcp", b)] = best(rows, lambda r: (float(r["c"]), r["rollout"]))[0]
    for b in DESPOT_BUDGETS:
        rows = load_rows(OUT / f"tune_despot_{profile}_{b}.jsonl")
        sel[("despot", b)] = best(rows, lambda r: (float(r["lam"]), r["default"]))[0]
    return sel


def paper_setting(solver, budget):
    if solver == "pomcp":
        return run_pomcp.chosen_setting(budget)
    return run_despot.chosen_setting(budget)


def tune():
    pomcp_cfg = [(c, ro) for c in POMCP_C for ro in POMCP_ROLLOUTS]
    despot_cfg = [(lam, d) for lam in DESPOT_LAMBDA for d in DESPOT_DEFAULTS]
    # cheapest first, so early results arrive soon
    order = [("pomcp", 100), ("pomcp", 1000), ("despot", 100), ("pomcp", 10000), ("despot", 1000)]
    for solver, b in order:
        for profile in PROFILES:
            if solver == "pomcp":
                run("pomcp", pomcp_jobs(profile, b, TUNE_SEEDS, (10,), pomcp_cfg),
                    f"tune_pomcp_{profile}_{b}")
            else:
                run("despot", despot_jobs(profile, b, TUNE_SEEDS, (10,), despot_cfg),
                    f"tune_despot_{profile}_{b}")


def evaluate():
    for profile in PROFILES:
        for (solver, b), setting in tuned(profile).items():
            paper = paper_setting(solver, b)
            if (float(setting[0]), setting[1]) == (float(paper[0]), paper[1]):
                print(f"{profile} {solver} {b}: unchanged {setting}")
                continue
            costs = REVERSAL_COSTS if (solver == "pomcp" or b == 100) else (10,)
            jobs = (pomcp_jobs if solver == "pomcp" else despot_jobs)(
                profile, b, list(EVALUATION_SEEDS), costs, [setting])
            print(f"{profile} {solver} {b}: {paper} -> {setting}; {len(jobs)} episodes", flush=True)
            run(solver, jobs, f"eval_{solver}_{profile}_{b}")


def report():
    planner = {}
    for r in csv.DictReader(open(ROOT / "results/planner/episodes.csv")):
        planner[(r["delay_profile"], int(r["reversal_cost"]), int(r["seed"]))] = float(r["total_reward"])
    seeds = list(EVALUATION_SEEDS)
    idx = bootstrap_draws(len(seeds))
    committed = defaultdict(dict)
    for name in ("pomcp", "despot"):
        for r in csv.DictReader(open(ROOT / f"results/{name}/episodes.csv")):
            committed[(r["policy"], r["delay_profile"], int(r["reversal_cost"]))][int(r["seed"])] = \
                float(r["total_reward"])
    out = []
    for profile in PROFILES:
        sel = tuned(profile)
        for (solver, b), setting in sel.items():
            paper = paper_setting(solver, b)
            changed = (float(setting[0]), setting[1]) != (float(paper[0]), paper[1])
            path = OUT / f"eval_{solver}_{profile}_{b}.jsonl"
            new = defaultdict(dict)
            if changed and path.exists():
                for r in load_rows(path):
                    new[int(r["reversal_cost"])][int(r["seed"])] = float(r["total_reward"])
            costs = REVERSAL_COSTS if (solver == "pomcp" or b == 100) else (10,)
            for cost in costs:
                old_pol = [k for k in committed if k[1] == profile and k[2] == cost and
                           k[0].startswith(solver) and k[0].endswith(f"_{b}")]
                def gap(rew):
                    d = np.array([rew[s] - planner[(profile, cost, s)] for s in seeds])
                    boot = d[idx].mean(axis=1)
                    return d.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)
                row = {"delay_profile": profile, "solver": solver, "budget": b, "reversal_cost": cost,
                       "paper_setting": f"{paper[0]}/{paper[1]}", "tuned_setting": f"{setting[0]}/{setting[1]}",
                       "changed": changed}
                if old_pol:
                    g = gap(committed[old_pol[0]])
                    row.update(paper_gap=g[0], paper_lo=g[1], paper_hi=g[2])
                if changed and len(new[cost]) == len(seeds):
                    g = gap(new[cost])
                    row.update(tuned_gap=g[0], tuned_lo=g[1], tuned_hi=g[2])
                    # tuned minus paper setting, paired on the same seeds and bootstrap draws
                    d = np.array([new[cost][s] - committed[old_pol[0]][s] for s in seeds])
                    boot = d[idx].mean(axis=1)
                    row.update(diff=d.mean(), diff_lo=np.percentile(boot, 2.5),
                               diff_hi=np.percentile(boot, 97.5))
                out.append(row)
                print(row)
    fields = list(dict.fromkeys(k for r in out for k in r))
    with open(OUT / "report.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    {"tune": tune, "eval": evaluate, "report": report}[sys.argv[1]]()
