# Solver scaling follow-up

Both runs use horizon 20, default reply delays, reversal cost 10, and
scenario seeds 1000–1199. Episodes are paired with the `belief_planner`
rows in `results/scaling/episodes.csv` by graph size, graph ID, and seed.
The benchmark code is from `a5fc0584339106c2b4238c07e38b923423010baf`.
The exact-planner episode file has Git blob ID
`410ecb454760fc9e1bc314085ae22eccbd0b7326`.

## POMCP

The 1,000-simulation policy uses the shortest route to ED for its rollouts
and the exploration constant 10 selected on the original map. The run
covers 30 layouts, ten each at 20, 50, and 100 nodes, for 6,000 paired
episodes. Mean reward was lower than the exact planner's on all 30 layouts.
The size summary reports 95% percentile intervals from 2,000 crossed
bootstrap draws (RNG seed 20261203). Each draw resamples layout IDs and
scenario seeds within a size, using the same sampled seeds across layouts
and forming differences within matched episodes.

```sh
python -m experiments.scaling.solvers --solver pomcp --budget 1000
python -m experiments.scaling.summarize_pomcp
```

The run used eight worker processes on arm64 macOS with Python 3.11.16 and
NumPy 2.4.6. The source episode CSV contains wall-clock decision times, so
timings can vary with machine load.

## SARSOP pilot

The pilot covers graph ID 0 at 50 nodes. The policy matched the exact
planner's reward on all 200 matched episodes, with mean reward 21.425 for
each. Both made 82 correct deliveries. The matched-discount exact root
value, 20.918534, was inside SARSOP's printed bounds [20.9179, 20.9762].
SARSOP reached its nominal 60-second search limit. The solver process took
259.86 seconds including 162.29 seconds of model loading and policy
writeout. Its 9,169 alpha vectors occupied 3.03 GiB in the exported policy.
Evaluation used the shared undiscounted simulator and a disk-backed
alpha-vector index.

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python -m experiments.scaling.sarsop_pilot /path/to/pomdpsol --work-dir /path/to/pilot-work
```

The run used the APPL reference solver at commit
[`d914110`](https://github.com/AdaCompNUS/sarsop/commit/d9141104392fd0a7b35327fdf7d40ef4b71a13ca).
The arm64 macOS build dropped the x86-specific flags, used C++11 for C++
and GNU89 for C, default-initialized the two `SparseCol` iterators in
`src/MathLib/SparseMatrix.h`, and replaced the chained index checks in
`src/MathLib/MathLib.cpp` with explicit conjunctions. The runner puts the
exported model, solver log, policy and output data in its work directory.
Allow at least 7 GiB of free disk space for the policy and temporary index.
The pilot data live in a subdirectory so the full-grid aggregator uses
only full-grid runs.
