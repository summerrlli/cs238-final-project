# CS238 workshop follow-up results

The candidate action flip **disappears under a one-query budget**. Removing the J4–ALT detour does not remove the flip when later queries are allowed. The workshop result with stronger support is the observed change in hedge-point behavior as lateness becomes costly.

## Matched-delay and detour test

At time 2 at J2, the last status report is `ACT` sampled at time zero and the channel is clear. Horizon is 20, with query cost 5, reversal cost 10, and a lateness charge of 4 per step ending with a valid request. Delay laws A `{0:0.5, 5:0.5}` and B `{0:0.5, 3:0.25, 7:0.25}` both have mean 2.5 and a 50% reply probability by the tested entry and fallback cutoffs. The detour control removes only the J4–ALT edge. The shortest distances from the pre-entry nodes to the terminals are identical in both graphs. J4-to-ALT travel increases from 4 to 6 steps. The original simulator and exact planner came from the published Juli commit. [Simulator](https://github.com/summerrlli/cs238-final-project/blob/2562cf4e2fcdf7bc7f941e421d5798861f03bb0f/simulator.py) · [Exact planner](https://github.com/summerrlli/cs238-final-project/blob/2562cf4e2fcdf7bc7f941e421d5798861f03bb0f/belief_planner.py)

| Detour | Delay law | Unrestricted query advantage | One-query advantage |
| --- | --- | ---: | ---: |
| Open | A | −0.298144 | −0.298144 |
| Open | B | +0.066387 | −0.492518 |
| Removed | A | −0.298144 | −0.298144 |
| Removed | B | +0.057349 | −0.092422 |

Advantage is the exact expected reward of querying now minus the value of the best non-query action. In these four cases, the best non-query action is `MOVE(J3)`. Deferring retains the right to spend the available query later. The budgeted Bellman calculation and independent forward enumeration agreed to within `1e-10` for query and continue values in all four cells. The unrestricted flip is sensitive to the availability of later queries. The detour changes the single-query advantage for law B while the preferred action stays the same.

The checkpoint comparison used 500 matched seeds per cell and 12,000 total episodes across six policies. Each policy follows SUPPLY–J1–J2 before making its own decisions with at most one query. The exact one-query comparator optimizes movement and query timing after J2. V2 with fallback 3 matched fixed J2 on per-seed reward, query count, and terminal outcome across all 2,000 pairs. Original Eq. 2 with fallback disabled matched never-query on those fields. This test supports a comparison of these policies at the selected state and costs. [V2 policy and fallback](https://github.com/summerrlli/cs238-final-project/blob/0e8e325c2a9d38e43f74b516aa283a504658973a/commitment_policy_v2.py)

## Urgency trace audit

We replayed 500 matched seeds per cell with reversal cost 10, query cost 2, horizon 20, and lateness charges 0 and 2. All seven overlapping summary metrics agreed with the published study in every cell. Each row below is the percentage of episodes with the indicated event at least once. A pending wait means the planner chose `WAIT` at the hedge while a reply was already pending in the pre-action observation. [Published study data](https://github.com/summerrlli/cs238-final-project/blob/2562cf4e2fcdf7bc7f941e421d5798861f03bb0f/results/lateness/summary.csv) · [Original metric definition](https://github.com/summerrlli/cs238-final-project/blob/2562cf4e2fcdf7bc7f941e421d5798861f03bb0f/run_lateness.py)

| Delay | Lateness charge | Visits hedge | Queries at hedge | Waits at hedge with reply pending | Correct delivery |
| --- | ---: | ---: | ---: | ---: | ---: |
| Immediate | 0 | 100.0% | 100.0% | 0.0% | 54.8% |
| Immediate | 2 | 35.2% | 0.0% | 0.0% | 51.4% |
| Default | 0 | 70.4% | 35.0% | 43.0% | 48.2% |
| Default | 2 | 70.4% | 35.0% | 42.8% | 48.0% |

Among the **same 33 seeds** with correct ED deliveries in both immediate-reply conditions, mean arrival fell from **17 to 10 steps**. For the 58 seeds with correct ED deliveries in both default-delay conditions, mean arrival was **11.05 steps in each condition**. With default delays, 214 of the original 215 pending-wait episodes still contained a pending wait under urgency. The clean workshop headline is that the lateness charge changes proactive hedge querying under immediate replies, while pending waits persist under the tested default delay distribution.

## Reproduction

The bundle includes the pinned source files, experiment code, CSVs, and figure. Use Python 3.10 or newer with NumPy, pytest, and Matplotlib. Source blobs were checked by Git hash against `2562cf4e2fcdf7bc7f941e421d5798861f03bb0f` for the Juli planner and shared simulator and `0e8e325c2a9d38e43f74b516aa283a504658973a` for Summer's v2. All 14 pinned planner tests passed.

```sh
PYTHONPATH=pinned python -m pytest -q pinned/tests/test_belief_planner.py
PYTHONPATH=pinned python run_followup.py --smoke --output-dir smoke
PYTHONPATH=pinned python run_followup.py --output-dir results
PYTHONPATH=pinned python forward_verify.py
PYTHONPATH=pinned python audit/audit_urgency_traces.py
python plot_followup.py results/decision_values.csv audit/urgency_audit_summary.csv results/workshop_followup.png
```
