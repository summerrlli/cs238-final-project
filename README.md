# CS238 Final Project

## To Check or Not to Check? Commitment-Aware Task Verification for Hospital Delivery Robots

This project studies when a hospital delivery robot should verify that its task is still valid. A request may stay active, be redirected to another unit, or become invalid while the robot travels. Each verification costs something, and its reply arrives after a delay. The reply reports the request's status at the time the query was sent. The central question is whether verification decisions improve when they account for an upcoming commitment segment, where turning back is expensive.

## Repository layout

```
cs238/            the model and every policy (a Python package)
  request_model.py         T_Z, beliefs, timestamped delayed reports, one-query channel
  simulator.py             graph, reversal rule, actions, rewards, DeliveryEnv, run_episode
  policies.py              NeverQuery, PeriodicQuery, InfoAgeQuery, Scripted (tests)
  commitment_policy.py     commitment-aware query rule (proposal Eq. 2), optional info-age fallback
  commitment_policy_v2.py  v2 rule: adds the expected loss of a change that is never found
  belief_planner.py        exact finite-horizon belief-state planner
  pomdp_baselines.py       QMDP and myopic value-of-information
  pomcp.py, despot.py      online POMDP solvers
  sarsop_baseline.py       exports the model for SARSOP and runs its policy
experiments/      one runner per experiment; each writes results/<experiment>/
  common.py                shared grid (delays x reversal costs x seeds) and helpers
  run_*.py                 the experiments (table below)
  combine_experiment_results.py   paired comparisons -> results/baseline_sweep/, results/combined/
  scaling/                 random-graph scaling study
  demo.py, pilot.py, plot_graph.py, checkpoint.py
results/          committed outputs, one folder per experiment
figures/          hospital graph figure
tests/            pytest suites
paper/            ICAPS-27 short paper (AAAI-27 template)
writeup/          each author's sections, reports and notes
workshop_followup/  workshop follow-up study with its own pinned code (see its README)
tools/            anonymized export for double-blind supplementary material
reproduce_all.sh  tests, smoke runs, full runs, comparison tables
```

Run every script from the repository root as a module, for example `python -m experiments.run_ablation`. `--smoke` runs seeds 0–19 and writes to `results/<experiment>/smoke/`, which git ignores.

## Experiments

The main grid is 3 delay profiles (`immediate={0:1}`, `default=DELAY_PROBS`, `fixed_3={3:1}`) × reversal costs 0/10/20 × seeds 1000–1499, horizon 20. One scenario per (delay profile, seed) is shared by every policy and cost, so results pair by seed.

| Runner (`python -m experiments.…`) | Output | What it runs |
| ---- | ---- | ---- |
| `run_ablation` | `results/ablation/` | Commitment rule with and without its reversal term, both with the info-age-3 fallback (9,000 rows) |
| `run_baseline_sweep` | `results/baseline_sweep/episodes.csv` | Never query, periodic-3, info-age-3 (13,500 rows) |
| `run_planner_benchmark` | `results/planner/` | Exact belief-state planner (4,500 rows) |
| `run_pomdp_baselines` | `results/pomdp_baselines/` | QMDP and myopic VOI (9,000 rows) |
| `run_ablation_v2` | `results/ablation_v2/` | v2 rule with and without its reversal term, with and without the fallback |
| `run_pomcp` | `results/pomcp/` | POMCP at 100 / 1,000 / 10,000 simulations, tuned on seeds 0–199 |
| `run_despot` | `results/despot/` | DESPOT at 100 explorations (whole grid) and 1,000 (reversal cost 10) |
| `run_sarsop` | `results/sarsop/` | SARSOP at 10 s and 60 s (needs the `pomdpsol` binary) |
| `run_lateness` | `results/lateness/` | Main grid × lateness costs 0/1/2/4 × 7 policies |
| `run_sensitivity` | `results/sensitivity/` | One-factor sweeps of change rate, query cost, segment length, horizon |
| `run_timing` | `results/timing/` | All six original policies timed on one machine; checks rewards against the committed CSVs |
| `scaling.run` | `results/scaling/` | Planner and policies on 20/50/100-node random graphs |
| `combine_experiment_results` | `results/combined/` | `commitment_full` paired against every policy on the main grid |
| `pilot` | `results/pilot/` | 20-scenario pilot of the baselines |

**Commitment rule and its fallback.** Eq. 2 only checks before the robot enters J3-J4, and its delta assumes a missed change is still found later. Without a fallback the rule never queried in 6 of 9 settings and delivered to the wrong place whenever it missed a change. Both ablation arms therefore also query when the newest information is more than 3 steps old, so the ablation measures what the commitment term adds on top of info-age checking. The Eq.-2-only results are kept at commit `3042839`.

**Paired comparisons.** `combine_experiment_results` pairs `commitment_full` with each comparator by (delay profile, reversal cost, seed). It reports the mean reward difference with a 95% paired bootstrap interval (2,000 resamples, seed 20261130, as in the ablation), plus delivery rates, queries and reversals. Every input must have the shared header, all 9 cells and seeds 1000–1499, and unique policy names; `PATH@SUFFIX` renames one file's policies (used to keep the two v2 runs apart). `results/combined/` covers every main-grid result; `results/baseline_sweep/` keeps the Nov 30 comparison. Lateness, scaling, sensitivity and DESPOT (whose 1,000-exploration run covers one cost) use other grids and are reported separately. Decision timings are compared only with `--compare-timing`, and only when every CSV came from the same machine.

The [solver audit](results/solver_audit/README.md) covers direct paired DESPOT comparisons and fresh-scenario confirmation. The [scaling follow-up](results/scaling/solvers/README.md) records the 30-layout POMCP sweep and the 50-node SARSOP pilot. The [urgency figure package](workshop_followup/summer/README.md) reproduces the workshop figure and outcome counts.

## Reproducing results

1. Set up Python 3.10+ with the pinned packages in `requirements.txt` (numpy 2.5.5, matplotlib 3.11.2, pytest 9.2.0). Everything runs on a CPU.

   ```bash
   python3 -m venv ~/.venvs/cs238 && source ~/.venvs/cs238/bin/activate
   pip install -r requirements.txt
   ```

2. Run the tests and experiments. The script stops at the first error. The smoke runs take a few minutes; the full POMCP, DESPOT and lateness runs take hours.

   ```bash
   python -m pytest -q            # tests only
   bash reproduce_all.sh smoke    # tests + smoke runs
   bash reproduce_all.sh          # tests + smoke + full runs + comparison tables
   ```

   Full runs rewrite the committed CSVs in `results/`. Rewards and outcomes are deterministic by seed, so `git diff results/` should only show `decision_ms` and files derived from it. `run_timing` runs first and checks every non-timing column against the committed CSVs.

3. Compare timings only within one machine. `results/timing/` has the six original policies timed on the machine in `ENVIRONMENT.md`; the other `decision_ms` columns came from different machines.

4. Build the paper (AAAI-27 anonymous template, ICAPS short paper: 4 pages plus references):

   ```bash
   cd paper && latexmk -pdf main.tex
   ```

5. Make an anonymized copy for supplementary material. It goes to a folder outside the repo and fails if any name, username, email or course reference remains. Nothing is uploaded.

   ```bash
   python tools/anonymize_export.py /tmp/anon-export
   ```

`LICENSE` is MIT as a placeholder; the team must confirm it.

## Hospital graph (synthetic, not a real layout)

```
SUPPLY -1- J1 -1- J2 -1- J3 ===3=== J4 -1- ED
                   \                /
                    2-- ALT ---4---
```

Edge labels are travel steps. `J3 === J4` is the commitment segment σ.

**Reversal rule:** `c_rev` (default 10) is charged once each time the robot *starts* traveling backward (J4 → J3) on σ. That happens in two cases:

1. The robot leaves J4 toward J3.
2. The robot is partway along J3 → J4 and turns around.

Entering σ forward, continuing, and waiting on it cost nothing extra. SUPPLY, ED, and ALT are terminal: arriving at one ends the episode, so routes never pass through them.

## Time, actions, and costs

Each decision takes one time step. The hidden status then advances `z_t → z_{t+1}` using `T_Z`.

| Action | Effect | Cost |
| ------ | ------ | ---- |
| `MOVE(n)` | One unit along an edge. An edge of length L takes L steps, with a transit position `u->v(p)` between nodes. Mid-edge, the robot can continue or turn back. | `move_cost` (1), plus `c_rev` if the step is a reversal |
| `RETURN` / `REROUTE` | `MOVE` along the cheapest route to SUPPLY / ALT. Route cost includes `c_rev`. | Same as `MOVE` |
| `WAIT` | Stay in place. | `wait_cost` (1) |
| `QUERY` | Stop for one step and submit a query at time τ = t+1. The report is the true status `z_τ`, and it arrives at τ + D. At most one query can be pending, and the robot may move while it waits. | `query_cost` (2). This is the initiation cost and replaces the wait cost for that step. The delay itself costs nothing directly; any steps that pass are charged as usual. |

Delays come from `D ~ {0:.4, 1:.3, 2:.2, 3:.1}`. With D = 0, the report is usable at the very next decision.

The robot's belief is updated in two ways:

- Each step: `b ← b T_Z`.
- When a report arrives: `b_t = one_hot(z_τ) T_Z^(t-τ)`. The exponent counts from τ, not from the arrival time.

## Terminal outcomes and rewards (synthetic, configurable in `RewardConfig`)

| Outcome | Condition (status at the arrival time) | Reward |
| ------- | -------------------------------------- | ------ |
| `delivered_correct_ED` | Arrive at ED while ACT | +100 |
| `delivered_correct_ALT` | Arrive at ALT while RED | +100 |
| `wrong_destination` | ED while RED, or ALT while ACT | −50 |
| `delivered_invalid` | ED or ALT while INV (never counted as success) | −20 |
| `returned_after_invalid` | Arrive at SUPPLY while INV | 0 |
| `abandoned_valid` | Arrive at SUPPLY while ACT or RED | −60 |
| `timeout` | Horizon (20 steps) reached first | −40 |

## Request model

```
T_Z = [[0.85, 0.10, 0.05],    # ACT can stay, be redirected, or become invalid
       [0.00, 0.90, 0.10],    # RED can later become invalid
       [0.00, 0.00, 1.00]]    # INV is absorbing
```

These numbers are synthetic, not hospital data. `[1,0,0] T_Z^2 = [0.7225, 0.175, 0.1025]`.

Reports are exact about the status at τ, and delays are independent of `z`. The robot's actions do not affect the request.
