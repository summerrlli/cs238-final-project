"""Commitment-aware query rule (proposal Eq. 2) and its no-reversal-term ablation.

With info_age_threshold=k, the policy also queries when its newest report is
more than k steps old, like InfoAgeQuery. Eq. 2 assumes a missed change is
found later. Without this fallback the policy never queries after entering
J3-J4, so missed changes become wrong deliveries. None keeps the Eq. 2 rule.
"""

import math

from .policies import Policy, navigate
from .request_model import ACT, INV, RED, prob_reply_within
from .simulator import ALT, ED, MOVE, QUERY, SUPPLY, Action, Position


class CommitmentPolicy(Policy):
    NAME_PREFIX = "commitment"

    def __init__(self, rewards, delay_probs, *, commitment_weight=1.0, horizon=20,
                 info_age_threshold=None):
        self.rewards = rewards
        self.info_age_threshold = info_age_threshold
        self.delay_probs = delay_probs
        self.commitment_weight = commitment_weight
        self.horizon = horizon
        self.name = f"{self.NAME_PREFIX}_{'full' if commitment_weight else 'no_term'}"
        self.reset()

    def reset(self):
        self.entered_commitment = False

    def act(self, obs, graph):
        navigation = navigate(obs, graph)
        if self._should_query(obs, graph) or self._info_too_old(obs):
            return Action(QUERY)

        entry, exit_node = graph.commit_edge
        if (obs.position == Position(entry) and navigation.kind == MOVE
                and navigation.target == exit_node):
            self.entered_commitment = True
        return navigation

    def _info_too_old(self, obs):
        if self.info_age_threshold is None or obs.query_pending:
            return False
        return obs.t - obs.last_report.sample_time > self.info_age_threshold

    def _should_query(self, obs, graph):
        if (self.entered_commitment or obs.query_pending
                or obs.last_report.status != ACT or obs.position == Position(SUPPLY)):
            return False

        entry, exit_node = graph.commit_edge
        segment_length = graph.edge_length(entry, exit_node)
        steps_to_entry = graph.time_to(obs.position, entry)
        if not math.isfinite(steps_to_entry):
            return False

        # A query takes one step. Then navigation resumes while it is pending.
        entry_decision = obs.t + 1 + steps_to_entry
        if entry_decision >= self.horizon:
            return False
        steps_to_ed = graph.time_to(obs.position, ED)
        steps_via_entry = (
            steps_to_entry + segment_length + graph.time_to(Position(exit_node), ED)
        )
        if steps_via_entry != steps_to_ed:
            return False

        timely_probability = prob_reply_within(steps_to_entry, self.delay_probs)
        if timely_probability == 0:
            return False

        after_entry = Position(exit_node)
        if segment_length > 1:
            after_entry = Position(entry, exit_node, 1)
        forward_cost = (steps_to_entry + 1) * self.rewards.move_cost
        heuristic_reversal_cost = self.commitment_weight * self.rewards.reversal_cost
        redirected_penalty, invalid_penalty = self._missed_change_penalties(obs, steps_to_ed)
        delta_redirected = self._avoidable_cost(
            graph, obs.position, after_entry, ALT, forward_cost, heuristic_reversal_cost
        ) + redirected_penalty
        delta_invalid = self._avoidable_cost(
            graph, obs.position, after_entry, SUPPLY, forward_cost, heuristic_reversal_cost
        ) + invalid_penalty
        conditional_savings = obs.belief[RED] * delta_redirected + obs.belief[INV] * delta_invalid
        return timely_probability * conditional_savings > self.rewards.query_cost

    def _missed_change_penalties(self, obs, steps_to_ed):
        """Expected loss if a RED or INV change is never noticed.

        Eq. 2 assumes every change is found later, so this rule adds none.
        """
        return 0.0, 0.0

    def _avoidable_cost(self, graph, current, after_entry, destination, forward_cost, reversal_cost):
        move_cost = self.rewards.move_cost
        early = min(graph.step_cost_to(current, destination, move_cost, reversal_cost).values())
        late = min(graph.step_cost_to(after_entry, destination, move_cost, reversal_cost).values())
        return max(0.0, forward_cost + late - early)
