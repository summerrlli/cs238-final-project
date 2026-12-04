"""Tests for the info-age fallback in CommitmentPolicy."""

from cs238.commitment_policy import CommitmentPolicy
from cs238.policies import InfoAgeQuery
from cs238.request_model import ACT, DELAY_PROBS
from cs238.simulator import J3, J4, QUERY, Position, RewardConfig, Scenario, make_scenario, run_episode

DELAYS = ({0: 1.0}, DELAY_PROBS, {3: 1.0})


def test_fallback_off_by_default():
    rewards = RewardConfig(reversal_cost=0)
    scenario = Scenario((ACT,) * 21, (0,) * 20)
    assert run_episode(CommitmentPolicy(rewards, {0: 1.0}), scenario, rewards=rewards).query_count == 0


def test_fallback_equals_info_age_when_eq2_never_fires():
    """At reversal cost 0 Eq. 2 never fires, so this must match InfoAgeQuery(3)."""
    rewards = RewardConfig(reversal_cost=0)
    for delays in DELAYS:
        for seed in range(20):
            scenario = make_scenario(seed, delay_probs=delays)
            a = run_episode(CommitmentPolicy(rewards, delays, info_age_threshold=3), scenario, rewards=rewards)
            b = run_episode(InfoAgeQuery(3), scenario, rewards=rewards)
            assert a.trace == b.trace


def test_fallback_can_query_after_entering_commitment_segment():
    """Unlike the original rule, the fallback still queries once on J3-J4."""
    rewards = RewardConfig(reversal_cost=10)
    scenario = Scenario((ACT,) * 21, (0,) * 20)
    r = run_episode(CommitmentPolicy(rewards, DELAY_PROBS, info_age_threshold=3), scenario, rewards=rewards)
    on_segment = [row for row in r.trace if row["action"] == QUERY
                  and row["pos_before"] not in ("SUPPLY", "J1", "J2", "J3")]
    assert on_segment, "expected a fallback query on or after the commitment segment"
    assert str(Position(J3, J4, 1)) in [row["pos_after"] for row in r.trace]


def test_zero_cost_arms_still_identical_with_fallback():
    rewards = RewardConfig(reversal_cost=0)
    for delays in DELAYS:
        for seed in range(20):
            scenario = make_scenario(seed, delay_probs=delays)
            full = CommitmentPolicy(rewards, delays, info_age_threshold=3)
            ablated = CommitmentPolicy(rewards, delays, commitment_weight=0.0, info_age_threshold=3)
            assert run_episode(full, scenario, rewards=rewards).trace == \
                run_episode(ablated, scenario, rewards=rewards).trace
