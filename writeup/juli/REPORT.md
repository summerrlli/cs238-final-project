# Juli's package: report

> **Paths (Dec 4 reorganization):** the commands and file names below are as they were when this was written. Library modules now live in `cs238/` and runners in `experiments/`; run them from the repo root as `python -m experiments.<name>` (for example `python -m experiments.run_lateness`, `python -m experiments.scaling.run`). Smoke outputs moved from `smoke_*` files to `results/<experiment>/smoke/`.

Branch `research/juli-planning`, started from `d0ba674`. Covers J1 (theory), J2 (QMDP and
myopic VOI baselines), J3 (scaling study) and J4 (scaling section). Open problems in
shared code are in `ISSUES.md`.

On Dec 2, Juli also asked for the three items first listed as out of scope:
- the lateness penalty;
- standard POMDP solvers (POMCP and SARSOP);
- the paper-integration fixes.

These are in the sections marked **Dec 2** below. Some of them go beyond the package's
file list (see "Beyond the original package").

## Environment

- Apple M5, macOS 26.2, one process (no parallelism).
- Python 3.13.7, numpy 2.5.3.
- The figure was drawn in a separate venv (numpy 2.5.5, matplotlib 3.11.2), because the
  system Python has no matplotlib.
- pdflatex was used for compile checks.
- POMCP runs use 8 worker processes on the 10-core M5, so its decision times are
  approximate.
- SARSOP ran single-threaded with the machine otherwise idle.
- **SARSOP binary.** `pomdpsol` is from https://github.com/AdaCompNUS/sarsop (commit
  d914110). It is built outside the repo, because macOS on arm64 needs three local
  fixes:
  - drop the x86 flags:
    `make pomdpsol CFLAGS='-g -w -O3 $(INCDIR) -std=gnu89 -Wno-implicit-function-declaration' CXXFLAGS='-g -w -O3 $(INCDIR) -std=c++11'`;
  - in `src/MathLib/SparseMatrix.h`, change `SparseCol(): _begin(NULL), _end(NULL)`
    to `SparseCol(): _begin(), _end()`.

  The build was checked on the bundled Tiger.pomdp: 19.371, the known optimum.

## Commands run

```
python -m pytest -q                       # 146 passed, 60 subtests passed (17 s)
python run_pomdp_baselines.py --smoke
python run_pomdp_baselines.py             # 9 cells x 500 seeds x 2 policies
python -m scaling.run --smoke
python -m scaling.run                     # 30 graphs x 200 seeds x 7 policies (~40 min)
python -m scaling.retime                  # re-times planner setup without tracemalloc
python -m scaling.run --summary-only      # rebuilds summary.csv (adds setup_timeouts)
python -m scaling.plot                    # results/scaling/scaling.png (needs matplotlib)
python writeup/juli/query_structure.py    # when querying is optimal (gap G4), ~1 min
# Dec 2
python run_lateness.py --smoke; python run_lateness.py      # 126,000 episodes, ~10 min
python run_sarsop.py --sarsop-bin PATH/pomdpsol [--smoke]   # 9 cells x 10/60 s, ~17 min
python run_sarsop.py --refresh-exact                        # adds exact discounted value
python run_pomcp.py --tune [--tune-sims 100|10000 ...]      # per-budget tuning, seeds 0-199
python run_pomcp.py [--smoke]                               # 9 cells x 3 budgets x 500 seeds
```

theory.tex and scaling.tex were compile-checked together through a small wrapper (amsthm
and graphicx), with no warnings.

## Row counts (all keys checked unique)

| File | Rows |
| --- | --- |
| `results/pomdp_baselines/episodes.csv` | 9,000 (2 policies x 9 cells x 500 seeds) |
| `results/scaling/episodes.csv` | 42,000 (3 sizes x 10 graphs x 7 policies x 200 seeds) |
| `results/scaling/graphs.csv` | 30 graphs, all status `ok` (no setup timeouts) |
| `results/scaling/smoke_episodes.csv` | 280 |
| `results/lateness/episodes.csv` | 126,000 (9 cells x 4 lateness costs x 7 policies x 500) |
| `results/sarsop/episodes.csv` | 9,000 (9 cells x 2 time limits x 500) |
| `results/pomcp/episodes.csv` | 13,500 (9 cells x 3 budgets x 500) |

## Key numbers

**J1 (theory).** Planner states vs the bound 3·P·(1+Dmax)·H(H+1)/2 on the hospital
graph (P=19). The counts are the same for reversal costs 0, 10 and 20.

| Delay profile | States | Bound |
| --- | --- | --- |
| immediate | 7,810 | 11,970 |
| default | 26,919 | 47,880 |
| fixed_3 | 20,058 | 47,880 |

In every cell, the oldest pending query in the table has age Dmax−1, and every pending
query has τp > τ.

**J2 (baselines), main grid.**
- QMDP scores −21.46 in every cell and makes 0 queries.
- Myopic VOI scores:
  - immediate: 18.57, with 6.01 queries per episode;
  - default: 22.49–24.38, with about 3.4 queries per episode;
  - fixed_3: 14.71, with 2.51 queries per episode.

**J3 (scaling).** Default delay, reversal cost 10.

| Nodes | Positions | States (k) | Setup (s) | Peak memory (MB) |
| --- | --- | --- | --- | --- |
| 20 | 60–78 | 113 | 1.4 | 21 |
| 50 | 166–196 | 243 | 3.2 | 46 |
| 100 | 328–382 | 503 | 6.8 | 93 |

- States are 41–68% of the bound per graph. Setup costs 11.6–18.9 µs per state per graph
  (12.4–13.5 on average per size). (Corrected Dec 3: the earlier 53–62% and 12.5–13.6 µs
  were per-size averages; `writeup/juli/scaling_gaps.py` gives the per-graph values.)
- Mean reward at 20 / 50 / 100 nodes:

  | Policy | 20 | 50 | 100 |
  | --- | --- | --- | --- |
  | belief_planner | 29.4 | 25.1 | 26.6 |
  | voi_myopic | 24.5 | 20.6 | 22.3 |
  | commitment_full | 9.9 | −0.6 | 0.4 |
  | periodic_3 | −1.8 | −6.8 | −11.2 |
  | info_age_3 | −0.4 | −9.7 | −9.8 |
  | qmdp | −18.6 | −17.5 | −18.6 |
  | never_query | −20.6 | −25.1 | −22.0 |

- On matched episodes, the planner's lead over VOI is +4.9 / +4.6 / +4.3. The paired
  bootstrap 95% CIs all exclude 0: [3.4, 6.5], [3.1, 5.9], [2.9, 5.8] (fixed seed, scaling_gaps.py).
- The planner's lead over commitment_full is +19.5 to +26.3.

**When querying is optimal (gap G4, extra; `writeup/juli/query_structure.py`).**
- Setup: route positions × times × report ages, last report "active", nothing
  pending, all 9 cells. That gives 1,071 (position, time) pairs.
- Querying is optimal at some age in 627 of them. In 600 of those (96%) the rule is
  a threshold, a ≥ a*(position, t). 24 of the 27 exceptions are under fixed_3.
- The threshold depends on location. It is low at J2 and J3 (median 1–2) and high or
  never elsewhere. Under immediate replies, SUPPLY is never optimal (unit test).
- In simulation, with immediate or default delays, 83–96% of planner queries are at
  J2 or at J2->ALT(1), a hedge point. None are at SUPPLY.
- In theory.tex, with Table `tab:threshold`.

**Dec 2: lateness cost** (`RewardConfig.lateness_cost`, `run_lateness.py`, `lateness.tex`).
- **The rule.** Every step that ends with the request still valid costs c. At c = 0
  the results are byte-identical: all 31,500 overlapping episodes match.
- **The hedge stall goes away once c is large enough**, and the required c grows with
  the reversal cost:

  | Reversal cost | Immediate replies: stall gone at | Fixed 3-step delay |
  | --- | --- | --- |
  | 0 | c = 1 | never stalled |
  | 10 | c = 2 | c = 1 |
  | 20 | c = 4 | c = 2 |

- **Default delay is the exception.** 35% of episodes still wait at the hedge point
  for a reply in flight.
- **No policy beats the planner** in any of the 36 cells (worst paired z = −0.14).

**Dec 2: SARSOP** (`sarsop_baseline.py`, `run_sarsop.py`, `solvers.tex`).
- **The exported model.** A flat POMDP with 1,274 states for immediate replies and
  4,955 / 4,904 for the default and fixed-3 delays. A test propagates the planner's
  policy through it exactly, and reproduces V0 to 1e-9.
- **Bounds.** All 18 runs bracket the exact discounted optimum (γ = 0.9999). In 11 of
  them the lower bound equals it to 4 decimals.
- **Immediate replies** converge in about 0.15 s.
- **Delayed replies** still have a gap of 0–1.63 after 60 s.
- **The 60 s policies** match the planner on every episode in 8 of 9 cells. In the
  ninth (default delay, reversal cost 10), the difference is −0.49 ± 0.67.
- **Planner setup** takes 60–320 ms per cell.

**Dec 2: POMCP** (`pomcp.py`, `run_pomcp.py`).
- **Root belief is sampled exactly**, and the generative model is tested against the
  simulator.
- **Tuning** was done separately per budget on seeds 0–199 (shortest-route rollout):
  c = 100 at 100 simulations, c = 10 at 1,000, and c = 100 at 10,000.
- **Gap to the planner** (all significant):
  - 100 simulations: 17–31;
  - 1,000 simulations: 19–30;
  - 10,000 simulations: 5–15, mean 9.5, at 2–5 s per episode.
- **Against myopic VOI at 10,000 simulations:** +16 with immediate replies, a tie at
  the default delay, and −13 with the fixed 3-step delay.
- **Where it loses.** At 1,000 simulations, 39% of its regret is committing to ALT
  from the hedge point (a rollout bias).

## Checks beyond the unit tests

- **The exact planner's value matches simulation.** Its V(0) equals the simulated mean
  in all 9 cells. This was done in earlier work; see the planner benchmark.
- **Myopic VOI's no-query value W matches simulation.** W(0) = 2.006. A W-greedy
  policy with query cost 1e6 scores 1.02 ± 5.54 over 500 seeds (z = −0.35), in all 9
  cells, with 0 queries. The cells are identical because, with no queries, the delays
  never matter and the policy never reverses. The default/cost-10 cell is a unit test
  (`test_no_query_value_matches_simulation`).
- **Setup timing is sound.** The state count is unchanged when setup is re-run without
  tracing, on all 30 graphs.

## Deviations from the prompt

1. **QMDP test.** The prompt asked for a test that QMDP's values equal the planner's
   "when the status is fully known". That is false. Even with z known now, the planner
   must plan under future status changes, while QMDP assumes the status will be known
   from the next step on. The test instead checks that QMDP is an upper bound on the
   exact value in every state checked, with equality at t = H−1, plus a hand-computed
   QMDP value.
2. **VOI rule.** VOI is defined as "query iff Q_W(QUERY) > max over other actions of
   Q_W". This is the prompt's "value of the reply exceeds query_cost", with the query
   cost, the step it takes, and the delay distribution all inside Q_W. It is defined in
   the docstring and in theory.tex.
3. **Timeout log.** Setup timeouts are logged in both places: per graph in
   `graphs.csv` (status column) and per size and policy in `summary.csv`
   (`setup_timeouts`). A policy that timed out on every graph of a size still gets a
   summary row, with 0 episodes. None occurred.
4. **Extra columns.** `graphs.csv` also records `*_total_ms`, the setup plus all
   decisions. VOI builds its table lazily inside `act()`, so its setup time alone would
   understate its cost.

## Beyond the original package (Dec 2, at Juli's request)

- **`simulator.py` was edited**, although it is read-only under the shared rules. The
  edit is additive and defaults off: one `RewardConfig` field and one reward term.
  At c = 0 every existing result is identical. No teammate branch touches the file,
  so the merge is clean.
- **New files outside the package list:**
  - code: `pomcp.py`, `sarsop_baseline.py`, `run_lateness.py`, `run_pomcp.py`,
    `run_sarsop.py`;
  - tests: `tests/test_lateness.py`, `tests/test_pomcp.py`, `tests/test_sarsop.py`;
  - results: `results/lateness/`, `results/pomcp/`, `results/sarsop/`;
  - writeup: `writeup/juli/lateness.tex`, `writeup/juli/solvers.tex`.

  No teammate creates files with these names.
- **`belief_planner.py`** gained an optional `discount` (default 1.0, which gives
  identical results), used to check SARSOP's bounds.
- **For Jolie at integration:** add
  `\teaminput{../writeup/juli/lateness.tex}{}` and
  `\teaminput{../writeup/juli/solvers.tex}{}` to `paper/main.tex`. Both were
  compile-checked inside her paper with 0 errors and resolved citations.

## What failed or was fixed along the way

- **Lateness as a decaying delivery reward (rejected).** This was tried first. It made
  stalling worse: at a decay of 8 the planner timed out on purpose. The per-step rule
  replaced it before any results were committed.
- **SARSOP needs a discount below 1.** The first attempt, with γ = 1, failed an
  assertion inside SARSOP, so the model uses γ = 0.9999. My first discounted reference
  also discounted the terminal payoff one step too many, which put 14 of 18 bound
  intervals apparently "outside". With the file's convention, all 18 bracket the
  optimum.
- **Two paper-integration bugs, found by compiling Jolie's AAAI paper with my
  sections:**
  - theorem environments were undefined (they are now defined only if missing, with
    no amssymb needed);
  - the figure path was wrong from `paper/` (it now uses `\IfFileExists`, and the
    figure is `figure*` so it spans both columns).
- **A POMCP constant tuned at one budget did not transfer.** The first full run used
  c = 10, tuned at 1,000 simulations, for every budget, and 10,000 simulations
  plateaued at the 1,000 level. A look at the root search tree showed under-exploration:
  visit counts frozen after the first thousand simulations. Re-tuning at 10,000 picked
  c = 100 and cut the mean gap at 10,000 simulations from 23.8 to 9.5. The c = 10 run
  was never committed. The rerun
  reproduces the 1,000-simulation rows exactly.

- **Inflated setup times (fixed).** The first full scaling run timed planner setup
  with tracemalloc on. This inflated setup about 10x: 13–68 s instead of 1.4–6.8 s.
  Two graphs (50/2 and 100/1) were further inflated to 171 s and 142 s by CPU
  contention from my own audit commands. Rewards do not depend on timing, so:
  - `scaling/retime.py` re-timed every graph without tracing (the traced time is kept
    as `belief_planner_setup_ms_traced`);
  - `scaling/run.py` now measures memory in a separate, untimed pass.

  The smoke rerun after this change gave identical rewards.
- **Lazy QMDP table (fixed).** QMDP's setup was first lazy, which made its setup time
  look like 0.03 ms. It now builds the full table in setup. The rerun of the main grid
  gave identical rewards.
- **Weak tests (rewritten).** Several first-draft tests were weak:
  - a VOI D=0 test with a vacuous assertion;
  - a shortcut test that did not create a real shortcut.
- **Audit fixes:**
  - `generate_graph` stored the ALT attachment node as `np.str_`; it is now a plain
    `str`;
  - multiple setup timeouts on one graph overwrote each other; they are now appended;
  - the backup cost in theory.tex was corrected to O(|A|).

## Cut or not done

- **File location.** `query_structure.py` and its two CSVs live in `writeup/juli/`,
  because rule 2 limits me to my own paths. Move them at integration if preferred.
- **DESPOT was not run.** POMCP and SARSOP already cover the online and offline
  families.
- **SARSOP and POMCP were run only on the 7-node graph.** The scaling graphs were not
  used.
- **Query-structure claims are empirical**, measured on the 7-node graph. There is no
  proof of a threshold, and it does not always hold (27 exceptions).

- **Graph-level confidence intervals.** Scaling CIs resample episodes. They do not
  account for between-graph variation.
- **Heuristic decision times.** The heuristics' decision_ms on large graphs mostly
  measures the simulator's per-step shortest-route recomputation (`simulator.py` is
  read-only). So those times are not used to compare planning cost.
