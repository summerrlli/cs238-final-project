# Issues found in read-only files

> **Paths (Dec 4 reorganization):** the commands and file names below are as they were when this was written. Library modules now live in `cs238/` and runners in `experiments/`; run them from the repo root as `python -m experiments.<name>` (for example `python -m experiments.run_lateness`, `python -m experiments.scaling.run`). Smoke outputs moved from `smoke_*` files to `results/<experiment>/smoke/`.

Under the shared rules I did not edit any of these files. Everything here was checked on branch `research/jolie-repro-paper` (base `d0ba674`). None of them is a correctness bug in the simulator or the planner. Items 1 and 2 affect how the paper describes results.

## 1. With the fallback, the ablation is the same as `info_age_3` (`run_ablation.py`, `commitment_policy.py`)

- `commitment_no_term` (`commitment_weight=0`, `info_age_threshold=3`) matches `info_age_3` on **all 4,500 episodes**: same outcome, reward, queries, reversals, travel and steps. At weight 0, Eq. 2 never fires, so only the info-age fallback acts.
- `commitment_full` matches `info_age_3` in 6 of 9 cells. It differs only in immediate/10 (476 of 500 seeds), immediate/20 (476) and default/20 (477).

**Effect on the paper:** "commitment term vs. no term" is the same comparison as "commitment rule vs. Info-age-3". It should be reported once, not as two separate results. `paper/main.tex` does this (the `w=0` column is omitted and the caption says why).

**Possible follow-up (owner: the person writing the heuristic):** decide whether `commitment_v2_*` should keep the same fallback. If it does, its ablation will again equal `info_age_3`.

## 2. Full reruns overwrite committed results (`run_ablation.py`, `run_baseline_sweep.py`, `run_planner_benchmark.py`, `pilot.py`, `plot_graph.py`)

- These scripts write to fixed paths under `results/` and `figures/` and have no output-folder option. So `reproduce_all.sh` rewrites committed files.
- I checked after a full run: every non-timing column matched row for row. The ablation CSV, baseline CSV, planner CSV, pilot CSV and planner smoke CSV all matched, and `paired_comparison.csv` and `paired_summary.csv` were byte-identical. The diffs were only in:
  - `decision_ms`
  - files derived from it (`summary.csv`, `setup_times.csv`, input hashes in `comparison_inputs.json` and `comparison_tables.md`)
  - `figures/hospital_graph.png`, which comes out 403×960 instead of 404×959 with matplotlib 3.11.2. That is a font-rendering difference, not a logic change.

**Suggestion:** add an `--out` option to each runner so reproduction can write elsewhere. Until then, run `git restore results figures` after `reproduce_all.sh` if you don't mean to commit new timings.

## 3. Two kinds of confidence intervals (`run_planner_benchmark.py`)

- `results/planner/summary.csv` gives `reward_ci_low/high` from a normal approximation, mean ± 1.96·SE, for the planner alone.
- Everything else uses a paired percentile bootstrap (2000 resamples, seed 20261130).
- Both are fine, but the paper should quote only one kind: the paired intervals from `combine_experiment_results.py`.

## 4. Committed timings come from different machines (all `results/*/episodes.csv`)

The `decision_ms` columns in `results/ablation/`, `results/baseline_sweep/` and `results/planner/` were measured on different laptops. This is not a code bug. Use `results/timing/` (one machine, all six policies) for any timing comparison.

## Checked and not an issue

- Planner keys match the ablation keys (`run_planner_benchmark.py --ablation-csv` passed in `reproduce_all.sh`).
- All 90 original tests pass, plus the 9 new combiner tests.
- The planner's exact expected value per cell (`setup_times.csv`) lies inside the 95% interval of its empirical mean in all 9 cells. For example, default/10 has exact 30.54 and empirical 31.10 [26.10, 36.10].
