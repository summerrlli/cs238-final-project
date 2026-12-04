"""Hidden request-status model and belief prediction.

The hidden status z_t is ACT, RED or INV and follows a Markov chain T_z.
The robot tracks a belief b_t(z). Status reports are timestamped and arrive
after a random delay D. This module is not a simulator or a planner.
"""

from dataclasses import dataclass

import numpy as np

ACT, RED, INV = 0, 1, 2  # active, redirected, invalid (fulfilled or canceled)
STATE_NAMES = ("ACT", "RED", "INV")

# T_Z[i, j] = P(z_{t+1} = j | z_t = i). Synthetic numbers, not hospital data.
# RED can later become INV. INV is absorbing.
T_Z = np.array([
    [0.85, 0.10, 0.05],
    [0.00, 0.90, 0.10],
    [0.00, 0.00, 1.00],
])

# Reply delay D (in steps) mapped to its probability. Also synthetic.
DELAY_PROBS = {0: 0.4, 1: 0.3, 2: 0.2, 3: 0.1}


def check_transition_matrix(T):
    """Raise ValueError unless T is a valid 3x3 transition matrix with INV absorbing."""
    T = np.asarray(T, dtype=float)
    if T.shape != (3, 3):
        raise ValueError(f"T must be 3x3, got shape {T.shape}")
    if (T < 0).any():
        raise ValueError("T has a negative probability")
    if not np.allclose(T.sum(axis=1), 1.0):
        raise ValueError("each row of T must sum to 1")
    if not np.allclose(T[INV], [0, 0, 1]):
        raise ValueError("INV must be absorbing")


def check_belief(b):
    """Return b as an array, or raise ValueError if it is not a distribution."""
    b = np.asarray(b, dtype=float)
    if b.shape != (3,) or (b < 0).any() or not np.isclose(b.sum(), 1.0):
        raise ValueError(f"not a probability vector over 3 states: {b}")
    return b


def sample_next_state(z, T, rng):
    """Draw z_{t+1} from row T[z]."""
    return int(rng.choice(3, p=T[z]))


def simulate_states(z0, steps, T, rng):
    """Return a sampled trajectory [z_0, z_1, ..., z_steps]."""
    states = [z0]
    for _ in range(steps):
        states.append(sample_next_state(states[-1], T, rng))
    return states


def predict_belief(b, T, steps=1):
    """Return b_{t+k} = b_t T^k.

    One step is proposal Eq. 1, which is just b @ T.
    With steps = 0, b is returned unchanged.
    """
    if steps < 0:
        raise ValueError("steps must be >= 0")
    check_transition_matrix(T)
    return check_belief(b) @ np.linalg.matrix_power(T, steps)


def predict_belief_stepwise(b, T, steps=1):
    """Same as predict_belief, but applies b @ T one step at a time."""
    if steps < 0:
        raise ValueError("steps must be >= 0")
    check_transition_matrix(T)
    b = check_belief(b)
    for _ in range(steps):
        b = b @ T
    return b


# ---- Delayed status reports ------------------------------------------------
# Assumptions:
#   1. A query sent at time tau reports z_tau exactly, not the status on arrival.
#   2. It arrives at tau + D. D is drawn from DELAY_PROBS, independent of z.
#   3. At most one query is outstanding. No other status info arrives.
#   4. The robot's actions do not change the request status.

@dataclass(frozen=True)
class StatusReport:
    status: int        # z observed at sample_time
    sample_time: int   # tau: when the query was sent
    receive_time: int  # tau + D: when the reply reaches the robot

    def __post_init__(self):
        if self.status not in (ACT, RED, INV):
            raise ValueError(f"status must be ACT, RED or INV, got {self.status!r}")
        if self.receive_time < self.sample_time:
            raise ValueError("receive_time must be >= sample_time")


def sample_delay(rng, delay_probs=DELAY_PROBS):
    """Draw a reply delay D. numpy raises ValueError if the probs are invalid."""
    return int(rng.choice(list(delay_probs), p=list(delay_probs.values())))


def prob_reply_within(k, delay_probs=DELAY_PROBS):
    """Return P(D <= k), the chance a reply arrives within k steps (proposal Eq. 2)."""
    probs = np.array(list(delay_probs.values()), dtype=float)
    if (probs < 0).any() or not np.isclose(probs.sum(), 1.0) or min(delay_probs) < 0:
        raise ValueError("delay_probs must be a distribution over delays >= 0")
    return sum(p for d, p in delay_probs.items() if d <= k)


def send_query(z_tau, tau, rng, delay_probs=DELAY_PROBS, delay=None):
    """Return the report for a query sent at time tau with true status z_tau.

    A given `delay` replaces the random draw. The simulator uses this so
    paired episodes see the same delays.
    """
    if delay is None:
        delay = sample_delay(rng, delay_probs)
    return StatusReport(z_tau, tau, tau + int(delay))


def belief_from_report(report, t, T):
    """Return the belief b_t after `report` arrived at or before time t.

    The report is exact at time tau, so the belief there is one-hot.
    The status kept changing while the reply was in transit, so we predict
    t - tau steps, not t - receive_time: b_t = one_hot(status) T^(t - tau).
    """
    if t < report.receive_time:
        raise ValueError("report has not arrived yet")
    b_tau = np.zeros(3)
    b_tau[report.status] = 1.0
    return predict_belief(b_tau, T, t - report.sample_time)


class QueryChannel:
    """Holds at most one outstanding status query (assumption 3)."""

    def __init__(self, rng, delay_probs=DELAY_PROBS):
        self.rng = rng
        self.delay_probs = delay_probs
        self.pending = None

    def send(self, z_tau, tau, delay=None):
        """Send a query at time tau; return its arrival time."""
        if self.pending is not None:
            raise RuntimeError("a query is already outstanding")
        self.pending = send_query(z_tau, tau, self.rng, self.delay_probs, delay)
        return self.pending.receive_time

    def receive(self, t):
        """Return the pending report if it has arrived by time t, else None."""
        if self.pending is None or t < self.pending.receive_time:
            return None
        report, self.pending = self.pending, None
        return report


def format_belief(b):
    """Format b like 'ACT=0.7225 RED=0.1750 INV=0.1025'."""
    return " ".join(f"{name}={p:.4f}" for name, p in zip(STATE_NAMES, b))
