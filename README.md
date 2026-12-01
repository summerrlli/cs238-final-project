# CS238 Final Project

## To Check or Not to Check? Commitment-Aware Task Verification for Hospital Delivery Robots

This project studies when a hospital delivery robot should verify that its task is still valid. A request may stay active, be redirected to another unit, or become invalid while the robot travels. Each verification costs something, and its reply arrives after a delay. The reply reports the request's status at the time the query was sent. The central question is whether verification decisions improve when they account for an upcoming commitment segment, where turning back is expensive.

## Current status (Nov 30)

**Implemented and tested:**

- The request-status model and a discrete-time delivery simulator on a small synthetic graph.
- Three baselines: never query, periodic query, and an information-age threshold.
- The commitment-aware query rule (proposal Eq. 2) with an info-age fallback (`commitment_policy.py`), plus the commitment-term ablation (`run_ablation.py`).
- An exact finite-horizon belief-state planner (`belief_planner.py`, `run_planner_benchmark.py`).
- A full comparison over 3 delay profiles x 3 reversal costs x 500 paired seeds (`combine_experiment_results.py`).

**Commitment rule and its fallback.** Eq. 2 only checks before the robot enters J3-J4, and its delta assumes a missed change is still found later. Without a fallback the rule never queried in 6 of 9 settings and delivered to the wrong place whenever it missed a change. Both ablation arms therefore also query when the newest information is more than 3 steps old, so the ablation measures what the commitment term adds on top of info-age checking. The Eq.-2-only results are kept at commit `3042839`.

```bash
python -m pytest -q                  # all tests
python demo.py                       # graph, belief example, 4 hand-checkable traces
python pilot.py                      # 20-scenario pilot -> results/
python plot_graph.py                 # figures/hospital_graph.png
python run_ablation.py               # results/ablation/ (9,000 rows)
python run_baseline_sweep.py         # results/baseline_sweep/episodes.csv (13,500 rows)
python run_planner_benchmark.py      # results/planner/ (4,500 rows)
python combine_experiment_results.py --ablation-csv results/ablation/episodes.csv \
    --planner-csv results/planner/episodes.csv   # results/baseline_sweep/comparison_tables.md
```

Requirements: Python 3.10+, NumPy, pytest, and Matplotlib (for figures). Everything runs on a CPU.

## Files

| File | Contents |
| ---- | -------- |
| `request_model.py` | `T_Z`, belief prediction, timestamped delayed reports, one-query channel |
| `simulator.py` | Graph, reversal rule, actions, rewards, `DeliveryEnv`, `run_episode` |
| `policies.py` | `NeverQuery`, `PeriodicQuery`, `InfoAgeQuery`, and `Scripted` (for tests) |
| `tests/` | pytest suites for the model, the simulator, and the pilot |
| `demo.py`, `pilot.py`, `plot_graph.py` | Reproducible scripts |
| `results/`, `figures/` | Pilot output and graph figure |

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

## Baseline sweep and comparison (branch `experiments/baseline-sweep`)

`run_baseline_sweep.py` runs `NeverQuery()`, `PeriodicQuery(3)`, and `InfoAgeQuery(3)` with the same settings as `run_ablation.py` on `experiments/ablation` (commit 3042839): horizon 20, `T_Z`, seeds 1000–1499, reversal costs 0/10/20, and delay profiles `immediate={0:1.0}`, `default=DELAY_PROBS`, `fixed_3={3:1.0}`. One scenario per (delay profile, seed) is shared by every policy and reversal cost. The output, `results/baseline_sweep/episodes.csv`, has 13,500 rows and uses the ablation CSV header.

`combine_experiment_results.py` pairs `commitment_full` with each comparator by (delay profile, reversal cost, seed). It reports the mean reward difference with a 95% paired bootstrap interval (2000 resamples, seed 20261130, the same as the ablation), plus correct and incorrect delivery rates, queries, and reversals. Decision timings are left out unless `--compare-timing` is passed, which is only valid when every CSV came from the same machine.

```bash
python run_baseline_sweep.py --smoke     # seeds 0-19 -> results/baseline_sweep/smoke/ (not committed)
python run_baseline_sweep.py             # seeds 1000-1499 -> results/baseline_sweep/episodes.csv
git fetch origin experiments/ablation
git show 3042839:results/ablation/episodes.csv > ablation_episodes.csv
python combine_experiment_results.py --ablation-csv ablation_episodes.csv
python combine_experiment_results.py --ablation-csv ablation_episodes.csv --planner-csv <planner episodes.csv>
```

Outputs in `results/baseline_sweep/`: `paired_comparison.csv`, `policy_summary.csv`, `comparison_tables.md`, `paired_comparison.png`, and `comparison_inputs.json` (input row counts and SHA-256 hashes).
