# Issues found (Juli)

> **Paths (Dec 4 reorganization):** the commands and file names below are as they were when this was written. Library modules now live in `cs238/` and runners in `experiments/`; run them from the repo root as `python -m experiments.<name>` (for example `python -m experiments.run_lateness`, `python -m experiments.scaling.run`). Smoke outputs moved from `smoke_*` files to `results/<experiment>/smoke/`.

These are problems in shared, read-only code or in the shared model. I have written
them up and not fixed them, per the shared rules.

## 1. No lateness penalty for the delivery (model gap; now an option, see below)

The only cost of delivering late is the per-step move/wait cost of 1, plus the −40
timeout at the horizon. As a result, the exact planner can optimally *stall*.

Example: immediate replies, reversal cost 10, the request stays active throughout. The
planner moves to J2→ALT(1), queries 5 times in place, then goes to ED and delivers at
t=16 (reward 75). It is waiting to see whether the request changes while it sits
near ALT.

This is correct for the current rewards: the planner's exact value matches the
simulated mean in all 9 cells. But a reviewer may object that an emergency delivery
should be urgent.

Suggested team decision: add a lateness cost to RewardConfig, for example a penalty
per step that a valid request remains undelivered, or a delivery reward that decays
with time. Then re-run every policy. This changes `simulator.py`, so it must be done
by the whole team at integration, not by one package.

**Update (done at Juli's request, Dec 2):**
- **What changed.** `RewardConfig.lateness_cost` (default 0) charges each step that
  ends with the request still valid. The simulator, the planner, QMDP, VOI, POMCP
  and the SARSOP export all model it.
- **Nothing existing changed.** At the default of 0 every existing result is
  byte-identical: all 31,500 overlapping episodes match.
- **The change to `simulator.py` is additive.** It adds one field and one reward
  term, and touches nothing that teammates' branches changed.
- **Results** (`run_lateness.py`, `writeup/juli/lateness.tex`): the stall at the
  hedge point disappears once the cost is large enough, and the required cost grows
  with the reversal cost. Under the default delays, 35% of episodes still wait at
  the hedge point for a reply in flight, which is rational. The ranking of policies
  is unchanged.
- **A decaying delivery reward was tried first and rejected.** It made stalling
  worse, because the fixed penalties for a wrong delivery or a timeout dominate as
  the upside shrinks.

## 2. Myopic VOI procrastinates when replies are immediate (expected behavior, reported)

`voi_myopic` compares "query once now, then never again" against "never query". With
immediate replies, this rule says to query at every step: right after a reply the
robot is certain, and one step later it is uncertain again. In an always-active
request it queried 16 times at SUPPLY, then rushed to ALT and delivered to the wrong
destination.

Over the immediate-delay cells it queries 6.0 times per episode and scores 18.6, below
its 22.5-24.4 under the default delays. It never once delivers correctly to ED (0 of 500
episodes).

This is a known weakness of myopic value of information, because it ignores the option
to query later. The code matches its definition (see the tests). Report it as a finding
about the baseline, not as a bug.

## 3. QMDP parks at the hedge point until the horizon (expected behavior, reported)

QMDP assumes the status will be revealed for free after one step, so in its model
waiting near both destinations is always worth it. In every episode it moves to
J2->ALT(1), waits there until the last steps, then delivers to ALT at t=20. That is
why it scores exactly −21.46 in every main-grid cell: it never queries, so delays do
not matter, and it never reverses, so reversal costs do not matter. Lateness costs
do not change this. The code matches QMDP's definition (see the tests). This is the
textbook failure of QMDP on information-gathering problems.
