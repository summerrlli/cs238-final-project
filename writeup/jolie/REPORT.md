# Report: reproducibility, timing, combiner, and paper skeleton

> **Paths (Dec 4 reorganization):** the commands and file names below are as they were when this was written. Library modules now live in `cs238/` and runners in `experiments/`; run them from the repo root as `python -m experiments.<name>` (for example `python -m experiments.run_lateness`, `python -m experiments.scaling.run`). Smoke outputs moved from `smoke_*` files to `results/<experiment>/smoke/`.

Branch `research/jolie-repro-paper`, based on `d0ba674`. All commands were run on Dec 1, 2026 on the machine in `ENVIRONMENT.md` (Apple M2 MacBook Air, 8 GB, macOS 26.5.2, Python 3.13.11, numpy 2.5.5, matplotlib 3.11.2, pytest 9.2.0), inside a virtual environment at `~/.venvs/cs238`.

## Summary

| Task | Status |
| ---- | ------ |
| R1 `requirements.txt`, `ENVIRONMENT.md`, `LICENSE` | Done. **The team must confirm the MIT license**; it is a placeholder, with the holder given as "The authors" so the repo stays anonymous. |
| R2 single-machine timing | Done. 27,000 rows; every non-timing column matches the committed CSVs (0 mismatches). |
| R3 `--extra-csv` + `tests/test_combine.py` | Done. 9 new tests; default outputs are byte-identical to before. Not run on Juli's or Summer's new CSVs, since those don't exist on this branch. |
| R4 `reproduce_all.sh` | Done. Smoke and full runs pass (exit 0). Integration lines are commented out. |
| R5 `tools/anonymize_export.py` | Done. The export passes the grep check, its tests pass, and its paper compiles. Nothing was uploaded. |
| R6 paper skeleton | Done. Compiles to 4 pages (about 3 of content plus references) with the official AAAI-27 kit. 24 references verified. |
| R7 admin checklist | Drafted in `writeup/jolie/admin_checklist.md`. People must do these by Dec 7. |
| R8 README | Done: a "Reproducing results" section and a file map that names the pending files. |

## Commands run

```bash
git fetch origin && git switch -c research/jolie-repro-paper d0ba674
python3 -m venv ~/.venvs/cs238 && ~/.venvs/cs238/bin/pip install numpy pytest matplotlib
python -m pytest -q                                   # before any change: 90 passed, 60 subtests
python run_timing.py --smoke                          # 1,080 rows
python run_timing.py                                  # 27,000 rows, 32 s, check passed
python combine_experiment_results.py --ablation-csv results/ablation/episodes.csv \
    --planner-csv results/planner/episodes.csv --out <scratch>/before   # before the --extra-csv change
python combine_experiment_results.py ... --out <scratch>/after          # after: all 5 outputs byte-identical
python -m pytest -q tests/test_combine.py             # 9 passed
PYTHON=~/.venvs/cs238/bin/python bash reproduce_all.sh  # run twice; both exit 0, about 1 min 40 s
git restore results figures                           # see "Reproduction rewrites committed files"
python tools/anonymize_export.py <scratch>/export     # passed; then pytest and latexmk inside the export
cd paper && latexmk -pdf main.tex                     # built in a scratch folder; 4 pages, no warnings
python -m pytest -q                                   # final: 99 passed, 60 subtests
```

## Tests

- Before changes: **90 passed** (60 subtests).
- After: **99 passed** (60 subtests). The 9 new tests in `tests/test_combine.py` cover:
  - a valid run without extras
  - two `--extra-csv` files, checking comparator order and an exact +5 difference
  - a duplicate key
  - a missing seed
  - name clashes with `periodic_3`, `commitment_full` and `commitment_no_term`
  - two extras sharing a name
  - a wrong header
- The anonymized export also passes the 99 tests.

## Row counts (all verified by the scripts)

| File | Rows | Notes |
| ---- | ---: | ----- |
| `results/timing/episodes.csv` | 27,000 | 6 policies × 9 cells × 500 seeds; unique keys |
| `results/timing/smoke/episodes.csv` | 1,080 | not committed |
| `results/ablation/episodes.csv` (existing) | 9,000 | re-verified by the timing check |
| `results/baseline_sweep/episodes.csv` (existing) | 13,500 | re-verified |
| `results/planner/episodes.csv` (existing) | 4,500 | re-verified; keys match the ablation keys |

**Row-for-row check** (`results/timing/reward_check.json`): every non-timing column was compared for each policy against its committed CSV:

- never_query, periodic_3, info_age_3 vs `results/baseline_sweep/episodes.csv`
- commitment_full, commitment_no_term vs `results/ablation/episodes.csv`
- belief_planner vs `results/planner/episodes.csv`

**Result: 4,500 compared per policy, 0 mismatched, 0 missing.**

## Timing (one machine; `results/timing/summary.csv`)

Decision time is the time inside `act()`, summed over an episode, averaged over all 4,500 episodes.

| Policy | Mean ms/episode | Median | p95 | ms per decision |
| ------ | ---: | ---: | ---: | ---: |
| never_query | 0.176 | 0.172 | 0.188 | 0.025 |
| periodic_3 | 0.141 | 0.153 | 0.180 | 0.013 |
| info_age_3 | 0.153 | 0.169 | 0.184 | 0.016 |
| commitment_full | 0.584 | 0.606 | 0.868 | 0.066 |
| commitment_no_term | 0.580 | 0.614 | 0.688 | 0.062 |
| belief_planner (online only) | 0.147 | 0.125 | 0.280 | 0.015 |

- **Planner setup** (value table, timed separately; `setup_times.csv`):
  - immediate: 74–76 ms, 7,810 states
  - default: 335–361 ms, 26,919 states
  - fixed_3: 177–179 ms, 20,058 states
- **Run-to-run variation:** a second full timing run differed from the committed one by −3.1% to −1.1% in means and −5.8% to +2.1% in p95.
- **Caveat:** never_query is the first policy run for each seed, and its per-decision time is about twice periodic_3's even though it does less work. This is most likely a warm-up or ordering effect inside Python. Differences of a few hundredths of a millisecond should not be interpreted.
- **What the numbers support:** every policy is far below 1 ms per episode. The commitment rule costs about 4× the simple rules. Once its table is built, the planner is as cheap online as the simple rules.

## Combiner (`--extra-csv`)

- `--extra-csv PATH` can be repeated. Each file must have the shared header, all 9 cells, seeds 1000–1499, no duplicate keys, and policy names not used by any earlier input (`commitment_full`, the baselines, `commitment_no_term`, the planner, or earlier extras). Its policies are added as comparators in the order given. Input labels are `extra_1`, `extra_2`, … in `comparison_inputs.json`.
- Without `--extra-csv`, all five outputs are byte-identical to the pre-change script on the same inputs. They also match the committed `results/baseline_sweep/` files, except for the absolute paths in `comparison_inputs.json`.
- **Not done (by design):** it was not run on `results/pomdp_baselines/` or `results/ablation_v2/`, because they only exist after integration.

## Reproduction rewrites committed files

The existing runners have no output-folder option (see `ISSUES.md` #2), so a full `reproduce_all.sh` rewrites committed files under `results/` and `figures/`. After both full runs:

- every non-timing column matched the committed rows (0 differing rows across the ablation, baseline, planner, pilot and timing CSVs)
- `paired_comparison.csv` and `results/ablation/paired_summary.csv` were byte-identical
- the only diffs were `decision_ms`, files derived from it, and `figures/hospital_graph.png`, which renders 1 px different with matplotlib 3.11.2

I restored the committed files with `git restore results figures` and did not commit the regenerated timings. `run_timing.py` runs first among the full runs, so its check compares against the committed CSVs before anything rewrites them.

## Paper (`paper/`)

- **Template:**
  - official AAAI-27 kit from https://aaai.org/authorkit27/ (https://aaai.org/wp-content/uploads/2026/10/AuthorKit27.zip)
  - `aaai2027.sty` and `aaai2027.bst` copied into `paper/`
  - anonymous mode: `\usepackage[submission]{aaai2027}`
- **Build:** `latexmk -pdf main.tex` gives **4 pages**: about 3 pages of content, with references running onto page 4. No warnings and no undefined citations. The PDF and build files are not committed.
- **Sections:** Introduction, Problem and Model, Theory, Policies, Commitment-Aware Query Rule, Experiments, Results, Related Work, Limitations.
  - Teammates' files are included with `\IfFileExists`: `writeup/juli/theory.tex`, `writeup/summer/heuristic.tex`, `writeup/juli/scaling.tex` and `writeup/summer/sensitivity.tex`.
  - When a file is missing, a boxed "Pending" placeholder appears instead. For the heuristic, a short description of the current `commitment_policy.py` rule appears.
- **Results section:** a table of **pre-integration** numbers from `results/baseline_sweep/policy_summary.csv` at `d0ba674`, marked in the source to regenerate after integration. It states the facts from `ISSUES.md` #1: the `w=0` ablation equals Age-3 on every episode, and the commitment term matters in only 3 of 9 settings.
- **Abstract:** a 141-word draft (also in the admin checklist), with pre-integration numbers.
- **At integration:**
  - The AAAI kit requires a **single source file** for the final upload, so inline every `\input` (teammates' files, `experiments_setup.tex`, `related_work.tex`).
  - Remove the Pending boxes.
  - Recheck the page count. There is room for about one more page.

## Citations

All 24 entries in `paper/references.bib` were checked against publisher records:

- Crossref DOI metadata, PubMed, and the NeurIPS, AAAI and IJCAI proceedings pages.
- A search agent did the first pass. I re-checked four entries myself against Crossref and PubMed: `li2024sampling`, `cheng2023stochastic`, `birkhoff2024integrating` and `katsikopoulos2003markov`.
- Each entry has the URL it was checked against in a comment.

**Proposal keys (all 6 kept):**

| Key | Paper | Note |
| --- | ----- | ---- |
| `kaelbling1998planning` | Planning and Acting in Partially Observable Stochastic Domains, AIJ 101 | |
| `memarzadeh2016value` | Value of Information in Sequential Decision Making…, RESS 154 | |
| `chiariotti2022query` | Query Age of Information, IEEE TCOM 70(3) | |
| `cheng2023stochastic` | Stochastic Scheduling of Autonomous Mobile Robots at Hospitals, PLOS ONE 18(10) | **Confirm with the proposal author.** The same authors have a 2023 Applied Sciences paper on multi-trip AMR scheduling. |
| `birkhoff2024integrating` | Integrating Collaborative Robots into a Complex Hospital Setting, Del. J. Public Health 10(5) | |
| `li2024sampling` | Sampling to Achieve the Goal: An Age-aware Remote MDP, IEEE ITW 2024 | **Confirm with the proposal author.** It is the only topic-relevant match found for the key. |

**Topic references (18 kept):**

| Topic | Keys |
| ----- | ---- |
| Value of information | `howard1966information`, `krause2009optimal`, `arayalopez2010pomdp`, `spaan2015decision` |
| Solvers | `littman1995learning` (QMDP), `silver2010monte` (POMCP), `somani2013despot`, `ye2017despot`, `kurniawati2008sarsop` |
| Delays and age of information | `katsikopoulos2003markov`, `kaul2012real`, `yates2021age` |
| Monitoring | `veloso1998rationale`, `fritz2007monitoring`, `ingrand2017deliberation` |
| Hospital and service robots | `ozkil2009service`, `holland2021service`, `veloso2015cobots` |

**Dropped or trimmed:**

- **Dropped:** a "Bačík et al. 2017" hospital-robot reference suggested from memory. It could not be verified and is not a hospital delivery paper.
- **Fields left out because they could not be confirmed:**
  - pages for the three NeurIPS papers (the official records have none)
  - editors for the RSS 2008 and ICAPS 2007 proceedings
  - publisher for Fritz & McIlraith 2007
  - full first names for Katsikopoulos & Engelbrecht (Crossref gives initials only)
- **Kept as in the IEEE record:** "Aanes" in `ozkil2009service`. It is probably "Aanæs", but the PDF was not checked.
- **DBLP:** its BibTeX pages were blocked by a bot check, so DBLP was not used.

## Anonymized export and mirror

`python tools/anonymize_export.py /path/outside/repo` does the following:

- **Copies** `git ls-files` into the given folder. It refuses a target inside the repo or one that isn't empty.
- **Skips** `writeup/*/REPORT.md`, `writeup/*/admin_checklist.md`, `instructions.txt`, `paper.txt`, files named like personal notes, and the tool itself.
- **Replaces:**
  - author names, including first names and lowercase folder names (`writeup/juli/` → `writeup/author-a/`, applied to paths and to the `\input` lines so the paper still builds)
  - emails, GitHub usernames and repository URLs
  - `/Users/<name>` paths
  - Stanford, CS238 and AA228
- **Checks** the result: it greps every file (binary files too) and every path for 18 identifying strings and exits with an error if any remain.
- **Verified:**
  - the check passes
  - a planted "Jolie Li" was caught
  - the export passes the 99 tests and its paper compiles

**Manual steps for an anonymous mirror** (people, not the agent):

1. Run the export into an empty folder outside the repo, after integration, so teammates' files are included.
2. Read the output folder yourself, especially `README.md`, `paper/` and every `writeup/*/` file. Make sure nothing identifying remains, such as acknowledgments, machine names in logs, or PDF metadata if a PDF is added.
3. Create a new GitHub repository under a throwaway account, or use a service such as https://anonymous.4open.science. That service mirrors an existing GitHub repo and hides the owner, so check that the repo's commit history and author emails are not exposed through it.
4. Push or upload only the exported folder. Do not push the original repo, because its git history contains our names.
5. Put the anonymized link in the paper or supplement. The CFP requires that it not change after submission, so freeze it.
6. Check the total supplement size (at most 100 MB) and that it is self-contained.

## Things that failed or were cut

- **First anonymizer version:** it only scrubbed capitalized names, so the lowercase `writeup/juli/` folders and `\input` paths would have leaked. It also did not check file paths. After I fixed that, my first replacement used underscores (`author_a`), which broke LaTeX inside the export. I switched to hyphens and verified that the export compiles.
- **First `reproduce_all.sh`:** it ran the timing check after the other full runs had already rewritten the CSVs, so the check compared against fresh output instead of the committed files. I moved it to run first.
- **First `ENVIRONMENT.md`:** it suggested a `.venv` inside the repo, which `.gitignore` doesn't cover (and `.gitignore` is not my file). It now suggests `~/.venvs/cs238`.
- **No timing comparison through the combiner.** `results/timing/episodes.csv` holds all six policies in one file, while the combiner expects the ablation and planner in separate inputs. Timing is summarized by `run_timing.py` instead.
- **Not run:** the combiner on Juli's or Summer's new CSVs, and the integration-only commands in `reproduce_all.sh`.
- **Not uploaded anywhere.**
- **Not committed:** the paper PDF.
- **No admin actions taken.** The self-nomination, abstract registration and email to staff are drafts for people to do.
- **PC requirement:** the ICAPS PC rule requires a prior peer-reviewed publication *and* reviewing experience. If no author meets both, the requirement is waived. Each author needs to check this honestly (see the admin checklist).
- **arXiv:** the CFP's arXiv quiet period (two weeks before the deadline until notification) has already started, so do not post a preprint.
