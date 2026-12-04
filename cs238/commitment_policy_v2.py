"""Commitment-aware verification with a penalty for leaving changes undiscovered."""

from .commitment_policy import CommitmentPolicy
from .request_model import prob_reply_within


class CommitmentPolicyV2(CommitmentPolicy):
    """Eq. 2 policy plus the expected loss of a change that is never found.

    Let s be the newest sample time, k the age threshold, m the moves left
    to ED, and H the horizon. The fallback query is due at f = max(t, s + k + 1).
    P(miss) = 1 - P(D <= min(t + m, H - 1) - (f + 1)). It is 1 if there is
    no fallback or f >= t + m. Later queries are ignored.
    """

    NAME_PREFIX = "commitment_v2"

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

    def _missed_change_penalties(self, obs, steps_to_ed):
        missed_probability = self._missed_status_probability(obs, steps_to_ed)
        redirected_loss = self.rewards.correct_delivery - self.rewards.wrong_destination
        invalid_loss = self.rewards.return_invalid - self.rewards.invalid_delivery
        return missed_probability * redirected_loss, missed_probability * invalid_loss

    def _should_query(self, obs, graph):
        fire = super()._should_query(obs, graph)
        if fire:
            self.eq2_query_steps.append(obs.t)
        return fire
