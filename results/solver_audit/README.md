# POMCP and SARSOP evaluation audit

The original seven-node grid uses three delay profiles, three reversal costs,
and scenario seeds 1000–1499. POMCP has 4,500 matched episodes per budget at
100, 1,000, and 10,000 simulations per decision. SARSOP has 4,500 per
budget at 10 and 60 seconds of offline search. The audit checks unique
policy, cell, and seed keys and uses exactly the same match against the
belief planner for each solver. It reproduces the 45 original POMCP and
SARSOP reward contrasts in `writeup/juli/solver_table.csv` and also reports
correct-delivery contrasts.
All 18 archived SARSOP runs bracket the exact discounted initial value at
APPL's printed precision, and eight bracket it using the printed values
as exact endpoints.

The DESPOT archive at `ee198ab9872982818e8d25187afbc533a0fa762d` has 4,500
episodes at 100 explorations in all nine cells and 1,500 episodes at 1,000
explorations in the three reversal-cost-10 cells. The audit verifies these
6,000 rows and compares them against the exact planner in
`archived_main_grid.csv`. The largest budget for each of POMCP and SARSOP is
also paired directly against each DESPOT budget on shared cells in
`paired_vs_despot.csv`. The archived DESPOT episode blob is
`2dc214160efd31631a62cc22b858aad3ce0d9210`.

## Confirmation

The prespecified comparison cells use the same seven-node map, a 20-step
horizon, reversal cost 10, and all three delay profiles. Each cell uses 500
new scenario seeds, 2000–2499. The exact planner, POMCP at 1,000 and
10,000 simulations, and SARSOP at a 60-second search cap all face the same
scenarios. The POMCP configurations are the original choices from tuning
seeds 0–199, with a separate search RNG for each scenario. SARSOP ran with
discount 0.9999. All rollout rewards are undiscounted.

At 10,000 simulations, POMCP trailed the exact planner by 6.210 reward with
immediate replies, 12.356 with default delays, and 13.922 with fixed
three-step delays. The three paired 95% intervals exclude zero. SARSOP
matched each of the 1,500 exact-planner episode rewards.

## POMCP tuning

The 10,000-simulation search originally tested five shortest-route
configurations on seeds 0–199 at the default delay and reversal cost 10.
We ran the eight missing configurations, covering the original six
exploration constants with both rollouts and retaining the previously
tested shortest-route setting at 160. The expanded table has 13
configurations with 200 episodes each. The shortest-route rollout at
`c=100` still had the highest mean tuning reward, 23.195.

## Paired statistics and timing

The main-grid and confirmation tables use pointwise 95% paired percentile
intervals. The same 2,000 seed resamples are reused across contrasts
within each table. Simulation counts, exploration counts, and offline
search caps are algorithm-specific budgets. The timing metadata distinguishes
the SARSOP solver-process wall time, which includes loading and writing its
policy, from the solver's search time. The POMCP episode timers were measured
in worker processes.

## Model checks

The POMCP check forces the same status and delay draws in the policy model
and the simulator. It matched 12,960 steps in 1,152 scripted episodes,
including all terminal outcomes and 288 reversals. An independent analytic
root reference covers 4,044 valid timing histories and 304,686 deterministic
quantile probes, checking current status and pending report jointly.

For SARSOP, the confirmation checks the matched-discount root bounds
against exact dynamic programming. It then propagates the saved alpha
policy's full probability distribution through the flat model, checks every
reachable action for legality, and compares the resulting undiscounted
expected reward with the exact planner. The three values agree within
`1e-10` and all 1,500 paired episode rewards also agree. These are
seven-node checks. The scaling results and the separate 50-node pilot
remain in `results/scaling/solvers/`.

## Reproduce

Regenerate the paired tables from the committed episodes without running
either solver. Run from the repository root with Python and NumPy.

```sh
python -m experiments.solver_audit \
  --fresh-dir results/solver_audit/confirmation --out /path/to/audit
```

To rerun the model check, confirmations, and tuning extension, use the
[APPL build described in the scaling notes](../scaling/solvers/README.md)
for the SARSOP command:

```sh
python -m experiments.check_pomcp_model --output /path/to/model-validation.json
python -m experiments.run_pomcp_confirmation --out /path/to/fresh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python -m experiments.run_sarsop_confirmation --sarsop-bin /path/to/pomdpsol --out /path/to/fresh
python -m experiments.solver_audit --fresh-dir /path/to/fresh --out /path/to/audit
python -m experiments.audit_pomcp_tuning --out /path/to/tuning
```

The two confirmation runners write episode CSVs. The SARSOP runner also
retains its model, policy, and log for each delay profile. These generated
models and policies stay in the scratch output directory.
