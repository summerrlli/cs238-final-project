# Summer experiment report

> **Paths (Dec 4 reorganization):** the commands and file names below are as they were when this was written. Library modules now live in `cs238/` and runners in `experiments/`; run them from the repo root as `python -m experiments.<name>` (for example `python -m experiments.run_lateness`, `python -m experiments.scaling.run`). Smoke outputs moved from `smoke_*` files to `results/<experiment>/smoke/`.

Base commit `d0ba674138a6105bd683bd9d087ad989b64d8754`.

## Commands and coverage

```sh
python -m pytest -q
python -m pytest -q tests/test_commitment_policy_v2.py
python run_ablation_v2.py --smoke
python run_ablation_v2.py
python run_sensitivity.py --smoke
python run_sensitivity.py
python -m pytest -q
```

The baseline suite passed 90 tests and 60 subtests. The new file passed all
17 tests. The final suite passed 107 tests and 60 subtests.

The full ablation produced 9,000 episodes with fallback 3 and 9,000 without
fallback. Each mode had nine cells, two policies, and 500 matched seeds per
cell. Both smoke variants produced 360 episodes. The sensitivity sweep
produced 12,000 episodes from 12 levels, five policies, and 200 seeds per
level. Its smoke run produced 1,200 episodes. All runs validated the episode
keys, and the four repetitions of the nominal sensitivity setting agreed on
the deterministic episode fields. The published CSVs contain the full runs.

## Main ablation findings

With fallback 3, the full-minus-no-term reward difference was **17.796** for
immediate replies at reversal cost 10 (95% paired bootstrap interval
[12.4992, 23.25025]) and **20.216** at cost 20 ([14.8216, 25.84445]). Each
gain was accompanied by 0.242 fewer reversals per episode and an increase in
mean queries from 1.432 to 1.752. The other seven fallback cells had zero
mean reward difference, with intervals [0, 0]. Without fallback, every
cell had a mean paired difference of zero and an interval of [0, 0].

The v2 no-term policy retains the missed-outcome term. Under default delays
that term is sufficient for Equation 2 to trigger in both arms, including at
zero reversal cost. With fallback 3 it triggers in all 500 episodes of each
default-delay cell in both arms. It also triggers in all 500 immediate-reply
episodes at costs 10 and 20 for the full arm, where the no-term arm triggers
in zero episodes. The immediate-reply cost-0 cell and all fixed-three-step
cells have zero Equation 2 triggers in both arms. Without fallback, both
arms trigger in all immediate and default cells and in none of the
fixed-three-step cells. An Equation 2 trigger is counted when the inequality
is satisfied, including any decision where the fallback would also query.

| Delay | Reversal cost | Full / no-term queries with fallback | Full / no-term queries without fallback |
| --- | ---: | ---: | ---: |
| Immediate | 0 | 1.000 / 1.000 | 2.218 / 2.218 |
| Immediate | 10 | 1.752 / 1.432 | 2.218 / 2.218 |
| Immediate | 20 | 1.752 / 1.432 | 2.218 / 2.218 |
| Default | 0 | 2.362 / 2.362 | 1.916 / 1.916 |
| Default | 10 | 2.426 / 2.426 | 1.916 / 1.916 |
| Default | 20 | 2.426 / 2.426 | 1.916 / 1.916 |
| Fixed 3 | 0 | 1.000 / 1.000 | 0.000 / 0.000 |
| Fixed 3 | 10 | 1.000 / 1.000 | 0.000 / 0.000 |
| Fixed 3 | 20 | 1.000 / 1.000 | 0.000 / 0.000 |

## Sensitivity findings

On the 200-seed nominal subset, v2 averaged **19.635** reward and the exact
planner averaged 36.440. At commitment length five, v2 averaged -4.010 and
the planner averaged 31.450, for a gap of 35.460. Increasing the request
change rate from 0.5 to 2 reduced v2 reward from 43.965 to -3.865. At query
cost 5, v2 matched the information-age baseline at 3.275. The planner had
higher empirical mean reward in every sensitivity setting.

## Run issues and limitations

All requested experiment cells finished. The estimated miss probability
uses the first fallback reply that could arrive before the final move. It
approximates whether the change is actionable at receipt and omits later
fallback queries. The sensitivity sweep varies one factor at a time, so it
does not measure interactions among factors. Decision timing is recorded for
reproduction and is not used to rank policies.

The first LaTeX check could not update the default user cache. The isolated
cache allowed TeX to run and exposed overwide tables and an equation, which
were shortened. PDF conversion also hit a missing cached font. The final
two-column check compiled both sections with `tectonic -C --outfmt xdv`.
See `ISSUES.md` for the reproduced shared-planner cache issue and the v2
integration constraint.

## Runtime environment

CPU-only on a MacBook Pro with an Apple M5 Pro, 18 CPU cores, and 64 GB RAM.
macOS 26.6.2 (25G83), arm64, Python 3.11.16, NumPy 2.4.6, pytest 9.1.1, and
Matplotlib 3.11.2. The experiment runs used the workspace Matplotlib cache.
