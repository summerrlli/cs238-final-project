#!/usr/bin/env bash
# Rerun the experiments: tests, then smoke runs (seeds 0-19), then full runs
# (seeds 1000-1499) and the comparison tables. Stops at the first error.
#
#   bash reproduce_all.sh          # tests + smoke + full
#   bash reproduce_all.sh smoke    # tests + smoke only
#   PYTHON=~/.venvs/cs238/bin/python bash reproduce_all.sh
#   SARSOP_BIN=PATH/pomdpsol bash reproduce_all.sh   # also run SARSOP (skipped otherwise)
#
# The full POMCP, DESPOT and lateness runs take hours. DESPOT resumes from its
# partial_*.jsonl files if interrupted; the others start over.
#
# Not rerun here: POMCP/DESPOT tuning (the committed results/*/tuning_*.csv
# files pick the settings), experiments/scaling/solvers.py, the scripts in
# writeup/juli/, and workshop_followup/ (see its README).
#
# Full runs rewrite the committed CSVs in results/. Rewards and outcomes are
# deterministic by seed, so `git diff results/` should only show decision_ms
# (and the figures/summaries that include it). Timing depends on the machine.
set -euo pipefail

cd "$(dirname "$0")"
PY="${PYTHON:-python}"
SARSOP_BIN="${SARSOP_BIN:-}"
MODE="${1:-all}"
step() { printf '\n==> %s\n' "$*"; }
run() { "$PY" -m "experiments.$1" "${@:2}"; }

step "Environment"
"$PY" --version
"$PY" -c "import numpy, matplotlib, pytest; print('numpy', numpy.__version__, '| matplotlib', matplotlib.__version__, '| pytest', pytest.__version__)"

step "Tests"
"$PY" -m pytest -q

step "Smoke runs (seeds 0-19, written to results/<experiment>/smoke/)"
run demo > /dev/null
for experiment in run_ablation run_baseline_sweep run_planner_benchmark run_timing \
                  run_pomdp_baselines run_ablation_v2 run_sensitivity run_pomcp run_despot \
                  run_lateness scaling.run; do
    run "$experiment" --smoke
done
if [[ -n "$SARSOP_BIN" ]]; then run run_sarsop --sarsop-bin "$SARSOP_BIN" --smoke; fi

if [[ "$MODE" == "smoke" ]]; then
    step "Smoke runs finished"
    exit 0
fi

step "Full runs (seeds 1000-1499)"
# Timing first, so its row-for-row check compares against the committed CSVs
# before the runs below rewrite them.
run run_timing
run pilot
run plot_graph
run run_ablation
run run_baseline_sweep
run run_planner_benchmark --ablation-csv results/ablation/episodes.csv
run run_pomdp_baselines
run run_ablation_v2
run run_sensitivity
run run_pomcp
run run_despot
run run_lateness
run scaling.run
run scaling.plot
if [[ -n "$SARSOP_BIN" ]]; then run run_sarsop --sarsop-bin "$SARSOP_BIN"; fi

step "Paired comparisons"
# The Nov 30 comparison (ablation, baselines, planner).
run combine_experiment_results \
    --ablation-csv results/ablation/episodes.csv \
    --planner-csv results/planner/episodes.csv \
    --out results/baseline_sweep
# Every result on the main grid -> results/combined/.
run combine_experiment_results \
    --ablation-csv results/ablation/episodes.csv \
    --planner-csv results/planner/episodes.csv \
    --extra-csv results/ablation_v2/episodes.csv \
    --extra-csv results/ablation_v2/no_fallback/episodes.csv@_no_fallback \
    --extra-csv results/pomdp_baselines/episodes.csv \
    --extra-csv results/pomcp/episodes.csv \
    --extra-csv results/sarsop/episodes.csv

step "All runs finished"
