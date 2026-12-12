"""Does SARSOP still need up to a minute if it is told what the robot observes directly?

    python writeup/juli/momdp_sarsop.py --sarsop-bin PATH/pomdpsol [--settings all|smoke]

Design, fixed before any result was seen.

The paper gives SARSOP a flat POMDP (cs238/sarsop_baseline.py). Here the same
model is written as a mixed-observability MOMDP (Ong et al. 2010) in POMDPX:
  X = (t, position) or END          fully observed
  Y = (z, pending)                  hidden; pending is none, ("got", j) or (j, k)
  T(x' | x, a)                      deterministic (moves do not depend on Y)
  T(y' | x, y, a), R(x, y, a)       from FlatModel.outcomes
  O(o | x', y')                     the reported status if pending = ("got", j)
The flat state (t, position, z, pending) is exactly the pair (x, y), so the
two files describe the same POMDP: the build asserts that every flat
transition and reward is reproduced, and that x' never depends on y.
Discount 0.9999 as in the paper; the exact planner's discounted value must lie
inside SARSOP's bounds.

Measured for each of the 9 settings and each encoding (flat and MOMDP), with
time limits 10 s and 60 s, on the same machine in the same session:
  bounds at the limit, and the first logged time at which the lower bound is
  within 0.01 of the exact discounted value ("time to optimal").
For the MOMDP 60 s policies, episodes on seeds 1000-1499 against the exact
planner's committed episodes (results/planner/episodes.csv): number of
episodes with the same reward, and the paired mean gap.

Pilot (--pilot): the 50-node graph 50/0 of the scaling study (default delay,
its reversal cost), MOMDP with a 60 s limit; wall time, peak memory and policy
size, to compare with the flat pilot reported in the paper.

Writes writeup/juli/momdp_sarsop/{bounds.csv, episodes.csv, pilot.json}.
"""

import argparse
import csv
import json
import re
import resource
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from cs238.belief_planner import BeliefPlanner  # noqa: E402
from cs238.request_model import ACT  # noqa: E402
from cs238.request_model import STATE_NAMES as STATUS  # noqa: E402
from cs238.sarsop_baseline import END, NONE, FlatModel  # noqa: E402
from cs238.simulator import HospitalGraph, RewardConfig, make_scenario, run_episode  # noqa: E402
from experiments.common import (DELAY_PROFILES, EVALUATION_SEEDS, HORIZON,  # noqa: E402
                                REVERSAL_COSTS, TimedPolicy, episode_row, write_csv)
from experiments.run_sarsop import DISCOUNT  # noqa: E402

OUT = HERE / "momdp_sarsop"
LIMITS = (10, 60)
TOL = 0.01


class MomdpModel:
    """The FlatModel's POMDP, factored into observed X = (t, pos) and hidden Y = (z, pending)."""

    def __init__(self, flat, reachable_only=False):
        """reachable_only: write T(y'|x,y,a) and R only for reachable flat states (x, y);
        every other row defaults to y' = Y[0] and reward 0. Those rows never hold belief."""
        self.f, self.reachable_only = flat, reachable_only
        xs = sorted({(s[0], s[1]) for s in flat.states if s != END}, key=repr)
        ys = sorted({(s[2], s[3]) for s in flat.states if s != END}, key=repr)
        y0 = (flat.start[2], flat.start[3])
        ys.remove(y0)
        self.X, self.Y = xs + [END], [y0] + ys  # Y[0] is the start, also used after END
        self.xi = {x: i for i, x in enumerate(self.X)}
        self.yi = {y: i for i, y in enumerate(self.Y)}
        self._build()

    def _build(self):
        """Tables T(x'|x,a), T(y'|x,y,a) and R(x,y,a), checked against the flat model."""
        f, A = self.f, range(len(self.f.actions))
        self.tx, self.ty, self.r = {}, {}, {}
        for x in self.X[:-1]:
            for a in A:
                nxt = set()
                for y in self.Y:
                    s = (x[0], x[1], y[0], y[1])
                    if self.reachable_only and s not in f.index:
                        continue
                    dist, exp_r = {}, 0.0
                    for p, s1, rew in f.outcomes(s, f.actions[a]):
                        exp_r += p * rew
                        x1 = END if s1 == END else (s1[0], s1[1])
                        y1 = self.Y[0] if s1 == END else (s1[2], s1[3])
                        nxt.add(x1)
                        if y1 not in self.yi:
                            # only from a flat state that cannot be reached; it never holds belief
                            assert s not in f.index, (s, s1)
                            y1 = self.Y[0]
                        dist[y1] = dist.get(y1, 0.0) + p
                    self.ty[(x, a, y)] = dist
                    self.r[(x, a, y)] = exp_r
                assert len(nxt) == 1, f"x' depends on y at {x}, action {a}: {nxt}"
                self.tx[(x, a)] = nxt.pop()
        self._check()

    def _check(self):
        """Every reachable flat transition and reward is reproduced exactly."""
        f = self.f
        for s in f.states:
            if s == END:
                continue
            x, y = (s[0], s[1]), (s[2], s[3])
            for a, act in enumerate(f.actions):
                flat = {}
                for p, s1, _ in f.outcomes(s, act):
                    flat[s1] = flat.get(s1, 0.0) + p
                x1 = self.tx[(x, a)]
                fact = {}
                for y1, p in self.ty[(x, a, y)].items():
                    s1 = END if x1 == END else (x1[0], x1[1], y1[0], y1[1])
                    fact[s1] = fact.get(s1, 0.0) + p
                assert flat.keys() == fact.keys() and all(abs(flat[k] - fact[k]) < 1e-12 for k in flat), s
                exp_r = sum(p * r for p, _, r in f.outcomes(s, act))
                assert abs(exp_r - self.r[(x, a, y)]) < 1e-9, s

    def write_pomdpx(self, path, discount=DISCOUNT):
        X, Y, nA = self.X, self.Y, len(self.f.actions)
        xn = lambda x: f"x{self.xi[x]}"  # noqa: E731
        yn = lambda y: f"y{self.yi[y]}"  # noqa: E731
        obs = [NONE] + list(STATUS)
        L = ['<?xml version="1.0" encoding="ISO-8859-1"?>', '<pomdpx version="1.0" id="delivery">',
             f"<Discount>{discount}</Discount>", "<Variable>",
             '<StateVar vnamePrev="x_0" vnameCurr="x_1" fullyObs="true">',
             f"<ValueEnum>{' '.join(xn(x) for x in X)}</ValueEnum></StateVar>",
             '<StateVar vnamePrev="y_0" vnameCurr="y_1" fullyObs="false">',
             f"<ValueEnum>{' '.join(yn(y) for y in Y)}</ValueEnum></StateVar>",
             f'<ObsVar vname="o"><ValueEnum>{" ".join(obs)}</ValueEnum></ObsVar>',
             f'<ActionVar vname="a"><ValueEnum>{" ".join(f"a{i}" for i in range(nA))}</ValueEnum></ActionVar>',
             '<RewardVar vname="r"/>', "</Variable>", "<InitialStateBelief>"]
        start = (self.f.start[0], self.f.start[1])
        for var, val in (("x_0", xn(start)), ("y_0", yn(Y[0]))):
            L += [f"<CondProb><Var>{var}</Var><Parent>null</Parent><Parameter type=\"TBL\">",
                  f"<Entry><Instance>{val}</Instance><ProbTable>1.0</ProbTable></Entry></Parameter></CondProb>"]
        L += ["</InitialStateBelief>", "<StateTransitionFunction>",
              '<CondProb><Var>x_1</Var><Parent>a x_0</Parent><Parameter type="TBL">',
              f"<Entry><Instance>* {xn(END)} {xn(END)}</Instance><ProbTable>1.0</ProbTable></Entry>"]
        for (x, a), x1 in self.tx.items():
            L.append(f"<Entry><Instance>a{a} {xn(x)} {xn(x1)}</Instance><ProbTable>1.0</ProbTable></Entry>")
        L += ["</Parameter></CondProb>",
              '<CondProb><Var>y_1</Var><Parent>a x_0 y_0</Parent><Parameter type="TBL">',
              f"<Entry><Instance>* {xn(END)} * {yn(Y[0])}</Instance><ProbTable>1.0</ProbTable></Entry>"]
        if self.reachable_only:
            L.append(f"<Entry><Instance>* * * {yn(Y[0])}</Instance><ProbTable>1.0</ProbTable></Entry>")
        for (x, a, y), dist in self.ty.items():
            if self.reachable_only and Y[0] not in dist:
                dist = {Y[0]: 0.0, **dist}  # override the default cell
            for y1, p in dist.items():
                L.append(f"<Entry><Instance>a{a} {xn(x)} {yn(y)} {yn(y1)}</Instance>"
                         f"<ProbTable>{p:.12g}</ProbTable></Entry>")
        L += ["</Parameter></CondProb>", "</StateTransitionFunction>", "<ObsFunction>",
              '<CondProb><Var>o</Var><Parent>a x_1 y_1</Parent><Parameter type="TBL">']
        for y in Y:
            o = STATUS[y[1][1]] if isinstance(y[1], tuple) and y[1][0] == "got" else NONE
            row = " ".join("1.0" if v == o else "0.0" for v in obs)
            L.append(f"<Entry><Instance>* * {yn(y)} -</Instance><ProbTable>{row}</ProbTable></Entry>")
        L += ["</Parameter></CondProb>", "</ObsFunction>", "<RewardFunction>",
              '<Func><Var>r</Var><Parent>a x_0 y_0</Parent><Parameter type="TBL">']
        for (x, a, y), v in self.r.items():
            if v:
                L.append(f"<Entry><Instance>a{a} {xn(x)} {yn(y)}</Instance><ValueTable>{v:.12g}</ValueTable></Entry>")
        L += ["</Parameter></Func>", "</RewardFunction>", "</pomdpx>"]
        Path(path).write_text("\n".join(L) + "\n")


class MomdpPolicy:
    """Act by the alpha vector of the observed x that maximizes alpha . b(y), with the exact belief."""

    def __init__(self, model, policy_path, name="sarsop_momdp"):
        self.m, self.name = model, name
        self.vecs = {}
        root = ET.parse(policy_path).getroot().find("AlphaVector")
        for v in root.findall("Vector"):
            xs = self.vecs.setdefault(int(v.get("obsValue")), ([], []))
            xs[0].append(int(v.get("action")))
            xs[1].append(np.array(v.text.split(), dtype=float))
        self.vecs = {k: (np.array(a), np.vstack(al)) for k, (a, al) in self.vecs.items()}
        self.count = sum(len(a) for a, _ in self.vecs.values())

    def reset(self):
        pass

    def act(self, obs, graph):
        f, rep = self.m.f, obs.last_report
        tp = obs.pending_sample_time if obs.query_pending else None
        b = f.belief(obs.t, obs.position, rep.status, rep.sample_time, tp,
                     arrived_now=rep.receive_time == obs.t)
        by = np.zeros(len(self.m.Y))
        for i in np.flatnonzero(b):
            s = f.states[i]
            by[self.m.yi[(s[2], s[3])]] += b[i]
        actions, alphas = self.vecs[self.m.xi[(obs.t, obs.position)]]
        return f.concrete(f.actions[int(actions[np.argmax(alphas @ by)])], obs.position)


def progress(log_text):
    """All (time, lower, upper) rows of pomdpsol's progress table."""
    return [(float(t), float(lo), float(hi)) for t, lo, hi in
            re.findall(r"^\s*([\d.]+)\s+\d+\s+\d+\s+(-?[\d.e+-]+)\s+(-?[\d.e+-]+)\s+", log_text, flags=re.M)]


def solve(bin_path, model_path, limit, policy_path):
    log = policy_path.with_suffix(".log")
    t0 = perf_counter()
    with open(log, "w") as f:
        subprocess.run([bin_path, str(model_path), "--timeout", str(limit), "-o", str(policy_path)],
                       stdout=f, stderr=subprocess.STDOUT, check=True)
    return perf_counter() - t0, progress(log.read_text())


def time_to(rows, target):
    hit = [t for t, lo, _ in rows if lo >= target - TOL]
    return hit[0] if hit else ""


def run_pilot(bin_path):
    """The flat pilot's graph 50/0, default delay, reversal cost 10, seeds 1000-1199, 60 s."""
    from cs238.request_model import DELAY_PROBS
    from experiments.scaling.run import OUT as SCALING_OUT, REVERSAL_COST, SEEDS
    from experiments.scaling.solvers import get_graph, get_scenario
    rewards, graph = RewardConfig(reversal_cost=REVERSAL_COST), get_graph(50, 0)
    t0 = perf_counter()
    flat = FlatModel(graph, DELAY_PROBS, rewards, HORIZON, move_labels="neighbors")
    mom = MomdpModel(flat, reachable_only=True)
    path = OUT / "pilot_50_0.pomdpx"
    mom.write_pomdpx(path)
    export_s = perf_counter() - t0
    pol = OUT / "pilot_50_0.policy"
    wall, rows = solve(bin_path, path, 60, pol)
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss  # bytes on macOS
    t, lo, hi = rows[-1]
    disc = BeliefPlanner(DELAY_PROBS, rewards, HORIZON, discount=DISCOUNT).setup(graph)
    assert lo - 1e-3 <= disc <= hi + 1e-3, (lo, disc, hi)
    t1 = perf_counter()
    policy = MomdpPolicy(mom, pol, name="sarsop_momdp_60s")
    load_s = perf_counter() - t1
    exact = {}
    for r in csv.DictReader(open(SCALING_OUT / "episodes.csv")):
        if (r["graph_size"], r["graph_id"], r["policy"]) == ("50", "0", "belief_planner"):
            exact[int(r["seed"])] = float(r["total_reward"])
    timed, gaps = TimedPolicy(policy), []
    for seed in SEEDS:
        res = run_episode(timed, get_scenario(seed), graph, rewards)
        gaps.append(res.total_reward - exact[seed])
    gaps = np.array(gaps)
    summary = {"flat_states": len(flat.states), "x_values": len(mom.X), "y_values": len(mom.Y),
               "actions": len(flat.actions), "export_s": export_s, "pomdpx_bytes": path.stat().st_size,
               "solver_reported_s": t, "solve_wall_s": wall, "peak_solver_rss_bytes": rss,
               "lower_bound": lo, "upper_bound": hi, "discounted_exact_value": disc,
               "time_to_optimal_lb_s": time_to(rows, disc), "policy_bytes": pol.stat().st_size,
               "policy_load_s": load_s, "alpha_vectors": policy.count, "episodes": len(gaps),
               "equal_episode_rewards": int(np.sum(np.abs(gaps) < 1e-9)), "mean_gap": float(gaps.mean())}
    (OUT / "pilot.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sarsop-bin", required=True)
    ap.add_argument("--settings", choices=("all", "smoke"), default="all")
    ap.add_argument("--no-flat", action="store_true", help="skip re-timing the flat encoding")
    ap.add_argument("--pilot", action="store_true", help="run only the 50-node pilot")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.pilot:
        return run_pilot(args.sarsop_bin)
    graph = HospitalGraph()
    cells = [(p, c) for p in DELAY_PROFILES for c in REVERSAL_COSTS]
    if args.settings == "smoke":
        cells = [("default", 10)]
    planner_eps = {}
    for r in csv.DictReader(open(ROOT / "results/planner/episodes.csv")):
        planner_eps[(r["delay_profile"], int(r["reversal_cost"]), int(r["seed"]))] = float(r["total_reward"])
    bounds, episodes = [], []
    for profile, cost in cells:
        delays, rewards = DELAY_PROFILES[profile], RewardConfig(reversal_cost=cost)
        flat = FlatModel(graph, delays, rewards, HORIZON)
        t0 = perf_counter()
        mom = MomdpModel(flat)
        build_s = perf_counter() - t0
        exact = BeliefPlanner(delays, rewards, HORIZON).setup(graph)
        disc = BeliefPlanner(delays, rewards, HORIZON, discount=DISCOUNT).setup(graph)
        tag = f"{profile}_{cost}"
        files = {"momdp": OUT / f"{tag}.pomdpx"}
        mom.write_pomdpx(files["momdp"])
        if not args.no_flat:
            files["flat"] = OUT / f"{tag}.pomdp"
            flat.write_pomdp(files["flat"], discount=DISCOUNT)
        for enc, path in files.items():
            for limit in LIMITS:
                pol = OUT / f"{tag}_{enc}_{limit}.policy"
                wall, rows = solve(args.sarsop_bin, path, limit, pol)
                t, lo, hi = rows[-1]
                inside = lo - 1e-3 <= disc <= hi + 1e-3
                row = {"delay_profile": profile, "reversal_cost": cost, "encoding": enc, "time_limit_s": limit,
                       "flat_states": len(flat.states), "x_values": len(mom.X), "y_values": len(mom.Y),
                       "solver_time_s": t, "wall_s": round(wall, 2), "lower_bound": lo, "upper_bound": hi,
                       "exact_discounted_value": disc, "exact_value": exact, "bracketed": int(inside),
                       "time_to_optimal_lb_s": time_to(rows, disc), "pomdpx_build_s": round(build_s, 2)}
                assert inside, row
                if enc == "momdp":
                    policy = MomdpPolicy(mom, pol, name=f"sarsop_momdp_{limit}s")
                    row["alpha_vectors"] = policy.count
                    if limit == 60:
                        timed = TimedPolicy(policy)
                        gaps = []
                        for seed in EVALUATION_SEEDS:
                            r = run_episode(timed, make_scenario(seed, HORIZON, delay_probs=delays), graph, rewards)
                            episodes.append(episode_row(profile, cost, seed, r, timed))
                            gaps.append(r.total_reward - planner_eps[(profile, cost, seed)])
                        gaps = np.array(gaps)
                        row.update(episodes_equal=int(np.sum(np.abs(gaps) < 1e-9)), mean_gap=gaps.mean())
                bounds.append(row)
                print({k: row[k] for k in ("delay_profile", "reversal_cost", "encoding", "time_limit_s",
                                           "lower_bound", "upper_bound", "exact_discounted_value",
                                           "time_to_optimal_lb_s")} | {k: row[k] for k in ("episodes_equal", "mean_gap") if k in row},
                      flush=True)
    fields = list(dict.fromkeys(k for r in bounds for k in r))
    with open(OUT / "bounds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(bounds)
    if episodes:
        write_csv(OUT / "episodes.csv", episodes)
    print(f"peak child RSS {resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20:.0f} MB")


if __name__ == "__main__":
    main()
