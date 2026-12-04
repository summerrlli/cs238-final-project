from dataclasses import replace

import pytest

from cs238.commitment_policy import CommitmentPolicy
from cs238.commitment_policy_v2 import CommitmentPolicyV2
from cs238.request_model import ACT, DELAY_PROBS, RED
from cs238.simulator import (ED, J1, J2, J3, MOVE, QUERY, REROUTE,
                             Action, DeliveryEnv, HospitalGraph, Position, RewardConfig,
                             Scenario, make_scenario, run_episode)


def test_pending_report_blocks_both_query_rules():
    scenario = Scenario((ACT,) * 21, (3,) * 20)
    rewards = RewardConfig(reversal_cost=20)
    policy = CommitmentPolicyV2(rewards, DELAY_PROBS, info_age_threshold=0)
    env = DeliveryEnv(scenario, rewards=rewards)
    env.step(Action(MOVE, J1))
    obs, _, _ = env.step(Action(QUERY))

    assert obs.query_pending and obs.t - obs.last_report.sample_time > 0
    assert policy.act(obs, env.graph) == Action(MOVE, J2)
    assert policy.eq2_query_count == 0


def test_zero_delay_reply_changes_the_next_decision():
    scenario = Scenario((ACT, ACT) + (RED,) * 19, (0,) * 20)
    rewards = RewardConfig(reversal_cost=10)
    policy = CommitmentPolicyV2(rewards, {0: 1.0})
    env = DeliveryEnv(scenario, rewards=rewards)

    env.step(policy.act(env.observe(), env.graph))
    assert policy.act(env.observe(), env.graph) == Action(QUERY)
    obs, _, _ = env.step(Action(QUERY))

    assert policy.eq2_query_steps == [1]
    assert obs.t == obs.last_report.sample_time == obs.last_report.receive_time == 2
    assert not obs.query_pending and obs.last_report.status == RED
    assert policy.act(obs, env.graph) == Action(REROUTE)


@pytest.mark.parametrize("fallback", [None, 3])
@pytest.mark.parametrize("delays", [{0: 1.0}, DELAY_PROBS, {3: 1.0}])
def test_zero_reversal_cost_arms_have_identical_traces(fallback, delays):
    rewards = RewardConfig(reversal_cost=0)
    full = CommitmentPolicyV2(rewards, delays, info_age_threshold=fallback)
    ablated = CommitmentPolicyV2(rewards, delays, commitment_weight=0,
                                 info_age_threshold=fallback)
    assert (full.name, ablated.name) == ("commitment_v2_full", "commitment_v2_no_term")
    for seed in range(20):
        scenario = make_scenario(seed, delay_probs=delays)
        assert run_episode(full, scenario, rewards=rewards).trace == run_episode(
            ablated, scenario, rewards=rewards
        ).trace
        assert full.eq2_query_steps == ablated.eq2_query_steps


@pytest.mark.parametrize("fallback", [None, 3])
@pytest.mark.parametrize("time, location", [(1, J1), (2, J2), (3, J3)])
def test_new_delta_adds_a_nonnegative_outcome_term(fallback, time, location):
    rewards = RewardConfig(reversal_cost=10)
    old = CommitmentPolicy(rewards, DELAY_PROBS, info_age_threshold=fallback)
    new = CommitmentPolicyV2(rewards, DELAY_PROBS, info_age_threshold=fallback)
    graph = HospitalGraph()
    obs = replace(DeliveryEnv(make_scenario(0)).observe(), t=time, position=Position(location))
    steps_to_ed = graph.time_to(obs.position, ED)
    missed = new._missed_status_probability(obs, steps_to_ed)
    assert old._missed_change_penalties(obs, steps_to_ed) == (0.0, 0.0)
    penalties = new._missed_change_penalties(obs, steps_to_ed)
    for penalty, loss in zip(penalties, (150, 20)):  # redirected (ALT), invalid (SUPPLY)
        assert penalty >= 0
        assert penalty == pytest.approx(missed * loss)


def test_fallback_arrival_deadline_accounts_for_query_step_and_horizon():
    graph = HospitalGraph()
    obs = replace(DeliveryEnv(make_scenario(0)).observe(), t=2, position=Position(J2))
    steps = graph.time_to(obs.position, ED)
    policy = CommitmentPolicyV2(RewardConfig(), DELAY_PROBS, info_age_threshold=3)
    assert policy._missed_status_probability(obs, steps) == pytest.approx(0.1)
    short = CommitmentPolicyV2(RewardConfig(), DELAY_PROBS, info_age_threshold=3, horizon=6)
    assert short._missed_status_probability(obs, steps) == pytest.approx(0.6)
    late = CommitmentPolicyV2(RewardConfig(), DELAY_PROBS, info_age_threshold=9)
    assert late._missed_status_probability(obs, steps) == 1.0


@pytest.mark.parametrize("fallback", [None, 3])
def test_prohibitive_query_cost_disables_only_the_equation(fallback):
    scenario = Scenario((ACT,) * 21, (0,) * 20)
    rewards = RewardConfig(query_cost=1e6)
    policy = CommitmentPolicyV2(rewards, {0: 1.0}, info_age_threshold=fallback)
    result = run_episode(policy, scenario, rewards=rewards)
    assert policy.eq2_query_count == 0
    assert (result.query_count > 0) == (fallback is not None)
