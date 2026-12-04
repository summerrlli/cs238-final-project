"""Baseline query policies.

Every policy sees only an Observation and navigates by the newest received
report. The t=0 assignment counts as an ACT report.
    ACT -> MOVE toward ED,  RED -> REROUTE to ALT,  INV -> RETURN.
The policies differ only in when they send a QUERY.
"""

from .request_model import INV, RED
from .simulator import ED, MOVE, QUERY, RETURN, REROUTE, Action


def navigate(obs, graph):
    status = obs.last_report.status
    if status == INV:
        return Action(RETURN)
    if status == RED:
        return Action(REROUTE)
    return Action(MOVE, graph.next_hop(obs.position, ED))


class Policy:
    name = "policy"

    def reset(self):
        pass

    def wants_query(self, obs):
        return False

    def act(self, obs, graph):
        if not obs.query_pending and self.wants_query(obs):
            return Action(QUERY)
        return navigate(obs, graph)


class NeverQuery(Policy):
    """Never query after departure. Always follow the original assignment."""
    name = "never_query"


class PeriodicQuery(Policy):
    """Query when `period` steps have passed since the last query.

    Before the first query, steps are counted from departure at t=0.
    """

    def __init__(self, period=3):
        self.period = period
        self.name = f"periodic_{period}"

    def wants_query(self, obs):
        last = obs.last_query_step if obs.last_query_step is not None else 0
        return obs.t - last >= self.period


class InfoAgeQuery(Policy):
    """Query when the newest report is more than `threshold` steps old.

    Age is t minus the sample time of the newest received report.
    """

    def __init__(self, threshold=3):
        self.threshold = threshold
        self.name = f"info_age_{threshold}"

    def wants_query(self, obs):
        return obs.t - obs.last_report.sample_time > self.threshold


class Scripted(Policy):
    """Play a fixed list of actions, then fall back to `navigate`. Used in tests."""
    name = "scripted"

    def __init__(self, actions):
        self.actions = list(actions)
        self.reset()

    def reset(self):
        self._i = 0

    def act(self, obs, graph):
        if self._i < len(self.actions):
            self._i += 1
            return self.actions[self._i - 1]
        return navigate(obs, graph)
