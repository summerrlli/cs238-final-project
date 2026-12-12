"""E12: why the optimal query rule is sometimes a band of report ages, not a threshold.

Run from the repo root: python writeup/juli/threshold_exceptions.py

Design (fixed before any run, 2026-12-11):
  * Same 9 main-grid settings, route positions and classification as query_structure.py
    (last report ACT, nothing pending; QUERY strictly optimal by more than 1e-9).
  * For every (setting, position, t) classified "band" or "gaps", look at the report ages
    ABOVE the largest age at which querying is optimal. For each such age record the belief
    b = e_ACT T^age, the optimal action, and the margin Q(best) - Q(QUERY).
  * Hypothesis to test (stated before running): querying stops being optimal at old ages
    because the belief is then nearly certain (mostly INV), so a reply is unlikely to change
    the action. Report the data whatever they show.
Writes writeup/juli/threshold_exceptions.csv and prints a summary.
"""

import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cs238.belief_planner import BeliefPlanner  # noqa: E402
from cs238.request_model import ACT  # noqa: E402
from cs238.simulator import QUERY, HospitalGraph, RewardConfig  # noqa: E402
from experiments.run_planner_benchmark import DELAY_PROFILES, HORIZON, REVERSAL_COSTS  # noqa: E402
from writeup.juli.query_structure import ROUTE, classify, query_ages  # noqa: E402

OUT = Path(__file__).resolve().parent / "threshold_exceptions.csv"


def describe(action):
    return action.kind if action.kind != "MOVE" else f"MOVE->{action.target}"


def main():
    graph = HospitalGraph()
    rows = []
    for profile, delay_probs in DELAY_PROFILES.items():
        for cost in REVERSAL_COSTS:
            planner = BeliefPlanner(delay_probs, RewardConfig(reversal_cost=cost), HORIZON)
            planner.setup(graph)
            for i, pos in enumerate(ROUTE):
                for t in range(i, HORIZON):
                    ages = query_ages(planner, t, pos)
                    kind = classify(ages, t)
                    if kind not in ("band", "gaps"):
                        continue
                    for a in range(ages[-1] + 1, t + 1):
                        qs = {act: planner.q_value(t, pos, ACT, t - a, None, act)
                              for act in planner.legal_actions(pos, None)}
                        best = max(qs, key=qs.get)
                        q_query = next(q for act, q in qs.items() if act.kind == QUERY)
                        b = planner.belief(ACT, t - a, t)
                        rows.append({"delay_profile": profile, "reversal_cost": cost,
                                     "position": str(pos), "t": t, "kind": kind,
                                     "band": f"{ages[0]}-{ages[-1]}", "age": a,
                                     "b_act": round(b[0], 4), "b_red": round(b[1], 4),
                                     "b_inv": round(b[2], 4), "best_action": describe(best),
                                     "margin_over_query": round(qs[best] - q_query, 4)})
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cases = {(r["delay_profile"], r["reversal_cost"], r["position"], r["t"]) for r in rows}
    first = {}
    for r in rows:  # the first age above each band
        k = (r["delay_profile"], r["reversal_cost"], r["position"], r["t"])
        first.setdefault(k, r)
    print("non-threshold cases with ages above the band:", len(cases))
    print("best action just above the band:", Counter(r["best_action"] for r in first.values()))
    print("b_inv just above the band: min %.3f median %.3f max %.3f" % (
        min(r["b_inv"] for r in first.values()),
        sorted(r["b_inv"] for r in first.values())[len(first) // 2],
        max(r["b_inv"] for r in first.values())))
    print("max(b) just above the band: min %.3f" % min(max(r["b_act"], r["b_red"], r["b_inv"])
                                                      for r in first.values()))
    print("all ages above the band, best action:", Counter(r["best_action"] for r in rows))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
