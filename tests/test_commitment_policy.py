import unittest

from cs238.commitment_policy import CommitmentPolicy
from cs238.request_model import ACT, RED, DELAY_PROBS
from cs238.simulator import (
                             J1,
                             J2,
                             J3,
                             J4,
                             MOVE,
                             QUERY,
                             REROUTE,
                             Action,
                             DeliveryEnv,
                             Position,
                             RewardConfig,
                             Scenario,
                             make_scenario,
                             run_episode,
                             )


class CommitmentPolicyTests(unittest.TestCase):
    def test_immediate_reply_reroutes_at_the_next_decision(self):
        scenario = Scenario((ACT,) * 3 + (RED,) * 18, (0,) * 20)
        rewards = RewardConfig(reversal_cost=10)
        policy = CommitmentPolicy(rewards, {0: 1.0})
        policy.reset()
        env = DeliveryEnv(scenario, rewards=rewards)

        for destination in (J1, J2):
            decision = policy.act(env.observe(), env.graph)
            self.assertEqual(decision, Action(MOVE, destination))
            env.step(decision)

        decision = policy.act(env.observe(), env.graph)
        self.assertEqual(decision, Action(QUERY))
        observation, _, _ = env.step(decision)

        self.assertEqual(observation.t, 3)
        self.assertEqual(observation.position, Position(J2))
        self.assertFalse(observation.query_pending)
        self.assertEqual(observation.last_report.status, RED)
        self.assertEqual(observation.last_report.sample_time, 3)
        self.assertEqual(observation.last_report.receive_time, 3)
        self.assertEqual(policy.act(observation, env.graph), Action(REROUTE))

        full = run_episode(policy, scenario, rewards=rewards)
        ablated_policy = CommitmentPolicy(rewards, {0: 1.0}, commitment_weight=0.0)
        ablated = run_episode(ablated_policy, scenario, rewards=rewards)
        self.assertEqual((full.query_count, full.outcome), (1, "delivered_correct_ALT"))
        self.assertEqual((ablated.query_count, ablated.outcome), (0, "wrong_destination"))

    def test_pending_query_keeps_normal_navigation_before_entry(self):
        scenario = Scenario((ACT,) * 21, (3,) * 20)
        rewards = RewardConfig(reversal_cost=20)
        policy = CommitmentPolicy(rewards, DELAY_PROBS)
        policy.reset()
        env = DeliveryEnv(scenario, rewards=rewards)

        for destination in (J1, J2):
            decision = policy.act(env.observe(), env.graph)
            self.assertEqual(decision, Action(MOVE, destination))
            env.step(decision)

        decision = policy.act(env.observe(), env.graph)
        self.assertEqual(decision, Action(QUERY))
        observation, _, _ = env.step(decision)
        self.assertTrue(observation.query_pending)
        self.assertEqual(observation.pending_sample_time, 3)

        for destination in (J3, J4):
            decision = policy.act(observation, env.graph)
            self.assertEqual(decision, Action(MOVE, destination))
            observation, _, _ = env.step(decision)
            self.assertTrue(observation.query_pending)
            self.assertEqual(observation.queries_sent, 1)

        self.assertEqual(observation.position, Position(J3, J4, 1))

    def test_zero_reversal_cost_yields_identical_traces(self):
        rewards = RewardConfig(reversal_cost=0)
        for delays in ({0: 1.0}, DELAY_PROBS, {3: 1.0}):
            full = CommitmentPolicy(rewards, delays)
            ablated = CommitmentPolicy(rewards, delays, commitment_weight=0.0)
            for seed in range(20):
                with self.subTest(delays=delays, seed=seed):
                    scenario = make_scenario(seed, delay_probs=delays)
                    full_result = run_episode(full, scenario, rewards=rewards)
                    ablated_result = run_episode(ablated, scenario, rewards=rewards)
                    self.assertEqual(full_result.trace, ablated_result.trace)
