"""Tests for RewardConfig.lateness_cost, charged each step that ends with z_{t+1} != INV.
Run: python -m pytest -q tests/test_lateness.py"""

import numpy as np
import pytest

from cs238.belief_planner import BeliefPlanner
from cs238.pomdp_baselines import QMDPPolicy
from cs238.request_model import ACT, DELAY_PROBS, INV, RED
from cs238.simulator import (ALT, ED, J1, J2, J3, J4, MOVE, Action, DeliveryEnv, HospitalGraph,
                             Position, RewardConfig, Scenario, make_scenario, run_episode)

H = 20
TO_ED = [Action(MOVE, n) for n in (J1, J2, J3, J4, J4, J4, ED)]  # arrives at t = 7


def scn(change_t=None, to=None):
    z = [ACT] * (H + 1)
    if change_t is not None:
        z[change_t:] = [to] * (H + 1 - change_t)
    return Scenario(tuple(z), tuple([0] * H))


def play(rewards, scenario, actions):
    env = DeliveryEnv(scenario, rewards=rewards)
    for a in actions:
        env.step(a)
    return env


def test_default_is_off():
    assert RewardConfig().lateness_cost == 0.0


def test_every_valid_step_is_charged():
    env = play(RewardConfig(lateness_cost=2.0), scn(), TO_ED)
    assert env.outcome == "delivered_correct_ED"
    assert env.total_reward == pytest.approx(100 - 7 - 2 * 7)
    assert env.totals["lateness"] == pytest.approx(-14)


def test_redirected_request_is_still_valid():
    env = play(RewardConfig(lateness_cost=2.0), scn(1, RED),
               [Action(MOVE, J1), Action(MOVE, J2), Action(MOVE, ALT), Action(MOVE, ALT)])
    assert env.outcome == "delivered_correct_ALT"
    assert env.total_reward == pytest.approx(100 - 4 - 2 * 4)


def test_steps_after_invalid_are_not_charged():
    # z_1 = ACT is charged. From z_2 on it is INV and not charged.
    env = play(RewardConfig(lateness_cost=2.0), scn(2, INV), TO_ED)
    assert env.outcome == "delivered_invalid"
    assert env.total_reward == pytest.approx(-20 - 7 - 2 * 1)


def test_timeout_steps_are_charged():
    env = play(RewardConfig(lateness_cost=2.0), scn(), [Action(MOVE, J1)] + [Action(MOVE, J2),
               Action(MOVE, J1)] * 9 + [Action(MOVE, J2)])
    assert env.outcome == "timeout"
    assert env.totals["lateness"] == pytest.approx(-2 * 20)


def test_zero_cost_adds_no_reward_term():
    env = play(RewardConfig(), scn(), TO_ED)
    assert "lateness" not in env.totals


def test_planner_value_matches_simulation_with_lateness():
    rewards = RewardConfig(reversal_cost=10, lateness_cost=2.0)
    planner, graph = BeliefPlanner(DELAY_PROBS, rewards, H), HospitalGraph()
    v0 = planner.setup(graph)
    x = np.array([run_episode(planner, make_scenario(s, H), graph, rewards).total_reward
                  for s in range(1000, 1500)])
    assert abs(x.mean() - v0) < 3 * x.std(ddof=1) / np.sqrt(len(x))


def test_qmdp_still_upper_bounds_planner_with_lateness():
    rewards = RewardConfig(lateness_cost=2.0)
    planner, qmdp = BeliefPlanner(DELAY_PROBS, rewards, H), QMDPPolicy(DELAY_PROBS, rewards, H)
    graph = HospitalGraph()
    planner.setup(graph)
    qmdp.setup(graph)
    for t in range(0, H, 3):
        for pos in (Position(J2), Position(J4), Position(J3, J4, 1)):
            exact = planner.value(t, pos, ACT, 0, None)
            upper = float(planner.belief(ACT, 0, t) @ [qmdp.value(t, pos, z) for z in range(3)])
            assert upper >= exact - 1e-9


def test_lateness_removes_hedge_point_stall():
    """At cost 0 the planner parks toward ALT and arrives at t=17. At cost 2 it arrives at t=10."""
    always = Scenario(tuple([ACT] * (H + 1)), tuple([0] * H))
    arrival = {}
    for cost in (0.0, 2.0):
        rewards = RewardConfig(reversal_cost=10, lateness_cost=cost)
        planner = BeliefPlanner({0: 1.0}, rewards, H)
        planner.setup(HospitalGraph())
        r = run_episode(planner, always, HospitalGraph(), rewards)
        assert r.outcome == "delivered_correct_ED"
        arrival[cost] = r.steps
    assert arrival == {0.0: 17, 2.0: 10}
