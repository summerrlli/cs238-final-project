"""Commitment-aware verification with a penalty for leaving changes undiscovered."""

import math

from commitment_policy import CommitmentPolicy
from request_model import ACT, INV, RED, prob_reply_within
from simulator import ALT, ED, SUPPLY, Position


class CommitmentPolicyV2(CommitmentPolicy):
    """Keep the original query gate, routing, and optional information-age rule.

    At decision t, let s be the newest report's sample time, k the age
    threshold, m the remaining ordinary moves to ED, and H the horizon.
    With fallback only, the first query is due at f = max(t, s + k + 1).
    If f >= t + m, ED is reached before this query. Otherwise the query
    takes one step and its reply arrives at f + 1 + D. Its last useful
    receipt time is the final move decision, min(t + m, H - 1). Thus
    P(miss) = 1 - P(D <= min(t + m, H - 1) - (f + 1)), or 1 if there
    is no fallback or no chance to send it before arrival. This estimate
    follows the ED route until the first fallback reply and treats a
    timely report as finding the change. It omits later queries and
    does not model the payoff of actions still available after receipt.
    """

    def __init__(self, rewards, delay_probs, *, commitment_weight=1.0, horizon=20,
                 info_age_threshold=None):
        super().__init__(rewards, delay_probs, commitment_weight=commitment_weight,
                         horizon=horizon, info_age_threshold=info_age_threshold)
        self.name = "commitment_v2_full" if commitment_weight else "commitment_v2_no_term"

    def reset(self):
        super().reset()
        self.eq2_query_steps = []

    @property
    def eq2_query_count(self):
        return len(self.eq2_query_steps)

    def _missed_status_probability(self, obs, steps_to_ed):
        if self.info_age_threshold is None:
            return 1.0
        fallback_decision = max(obs.t, obs.last_report.sample_time + self.info_age_threshold + 1)
        if fallback_decision >= obs.t + steps_to_ed:
            return 1.0
        latest_usable_time = min(obs.t + steps_to_ed, self.horizon - 1)
        delay_budget = latest_usable_time - (fallback_decision + 1)
        return max(0.0, 1.0 - prob_reply_within(delay_budget, self.delay_probs))

    def _delta_v2(self, graph, current, after_entry, destination, forward_cost,
                  reversal_cost, missed_probability, outcome_loss):
        travel_delta = self._avoidable_cost(
            graph, current, after_entry, destination, forward_cost, reversal_cost
        )
        return travel_delta + missed_probability * outcome_loss

    def _should_query(self, obs, graph):
        if (self.entered_commitment or obs.query_pending
                or obs.last_report.status != ACT or obs.position == Position(SUPPLY)):
            return False

        entry, exit_node = graph.commit_edge
        segment_length = graph.edge_length(entry, exit_node)
        steps_to_entry = graph.time_to(obs.position, entry)
        if not math.isfinite(steps_to_entry) or obs.t + 1 + steps_to_entry >= self.horizon:
            return False

        steps_to_ed = graph.time_to(obs.position, ED)
        steps_via_entry = (steps_to_entry + segment_length
                           + graph.time_to(Position(exit_node), ED))
        if steps_via_entry != steps_to_ed:
            return False
        timely_probability = prob_reply_within(steps_to_entry, self.delay_probs)
        if timely_probability == 0:
            return False

        after_entry = Position(exit_node) if segment_length == 1 else Position(entry, exit_node, 1)
        forward_cost = (steps_to_entry + 1) * self.rewards.move_cost
        reversal_cost = self.commitment_weight * self.rewards.reversal_cost
        missed_probability = self._missed_status_probability(obs, steps_to_ed)
        redirected_loss = self.rewards.correct_delivery - self.rewards.wrong_destination
        invalid_loss = self.rewards.return_invalid - self.rewards.invalid_delivery
        delta_redirected = self._delta_v2(
            graph, obs.position, after_entry, ALT, forward_cost, reversal_cost,
            missed_probability, redirected_loss,
        )
        delta_invalid = self._delta_v2(
            graph, obs.position, after_entry, SUPPLY, forward_cost, reversal_cost,
            missed_probability, invalid_loss,
        )
        savings = obs.belief[RED] * delta_redirected + obs.belief[INV] * delta_invalid
        if timely_probability * savings <= self.rewards.query_cost:
            return False
        self.eq2_query_steps.append(obs.t)
        return True
