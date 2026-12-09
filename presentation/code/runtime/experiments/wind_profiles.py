"""Wind disturbances, the open-loop observer baseline and paired statistics (numpy only).

The wind is applied by the environment as a world-frame force m * a_wind on the projectile.
Its size is set by the shift it causes at the nominal catch time, so every condition is
comparable across throws; ``equivalent_wind_speed`` converts it to a physical cross-wind.
No controller or estimator reads it. Each (seed, case, profile) draws its own wind from an
independent random stream, so every observer variant of a throw sees exactly the same wind.
"""
from dataclasses import dataclass
from math import comb, sqrt

import numpy as np

from controllers.ball_observer import BallObserver


PROFILES = ("calm", "steady", "gust", "strong")
DEFAULT_PROFILES = ("calm", "steady", "gust")
_PROFILE_ID = {name: i for i, name in enumerate(PROFILES)}

# Quadratic drag of the 50 mm, 60 g ball: a = 0.5 rho Cd A v^2 / m (rho 1.2, Cd 0.47).
DRAG_PER_SPEED2 = .5 * 1.2 * .47 * np.pi * .025**2 / .06


def equivalent_wind_speed(acceleration):
    """Cross-wind speed (m/s) whose drag on the ball gives this acceleration magnitude."""
    return float(np.sqrt(np.linalg.norm(acceleration) / DRAG_PER_SPEED2))


@dataclass(frozen=True)
class Wind:
    profile: str
    onset: float
    length: float
    acceleration: np.ndarray

    def at(self, t):
        if self.onset <= t + 1e-12 < self.onset + self.length:
            return self.acceleration
        return np.zeros(3)

    def displacement(self, t):
        """Extra ball displacement at time t caused by the wind alone (exact, piecewise)."""
        s = float(np.clip(t - self.onset, 0., self.length))
        after = max(t - self.onset - self.length, 0.)
        return self.acceleration * (.5 * s * s + s * after)


def wind_for(profile, seed, case, duration):
    """Horizontal wind sized by the ball shift it causes at the nominal catch time ``duration``.

    calm   none
    steady constant from launch, shift 5-15 cm (about 0.1-0.4 m/s^2, 3-6 m/s cross-wind)
    gust   one pulse of 150-300 ms starting 0.20-0.50 s after launch, shift 5-15 cm
    strong constant from launch, shift 25-40 cm: beyond the arm-only reach, used to decide
           whether a mobile base is needed
    """
    if profile not in _PROFILE_ID:
        raise ValueError(f"Unknown wind profile: {profile}")
    if not .3 < duration < 3.:
        raise ValueError("Nominal flight time out of range")
    rng = np.random.default_rng([seed, case, 571, _PROFILE_ID[profile]])
    azimuth = rng.uniform(-np.pi, np.pi)
    direction = np.array([np.cos(azimuth), np.sin(azimuth), 0.])
    if profile == "calm":
        return Wind(profile, 0., 0., np.zeros(3))
    if profile in ("steady", "strong"):
        shift = rng.uniform(.05, .15) if profile == "steady" else rng.uniform(.25, .40)
        return Wind(profile, 0., np.inf, 2 * shift / duration**2 * direction)
    onset, length, shift = rng.uniform(.20, .50), rng.uniform(.15, .30), rng.uniform(.05, .15)
    after = max(duration - onset - length, 0.)
    return Wind(profile, onset, length, shift / (.5 * length**2 + length * after) * direction)


class WindForce:
    """``frame_observer`` hook for ``run_case``: called at t=0 and after every physics step,
    it sets the force that acts during the next step. It only writes ``xfrc_applied``."""

    def __init__(self, wind, inner=None):
        self.wind = wind
        self.inner = inner
        self.body = None
        self.mass = None

    def __call__(self, model, data, info):
        if self.body is None:
            body = model.body("projectile")
            self.body, self.mass = body.id, float(body.mass[0])
        data.xfrc_applied[self.body, :3] = self.mass * self.wind.at(float(data.time))
        if self.inner is not None:
            self.inner(model, data, info)


class FrozenObserver(BallObserver):
    """Open-loop baseline: plan from the first ballistic estimate and never update the ball
    forecast. The arm-side MPC still runs, so only ball feedback is removed."""

    def sample(self, now, position):
        estimate = super().sample(now, position)
        if self.first_estimate is not None:
            self.estimate = self.first_estimate
            return self.first_estimate
        return estimate


# --- paired statistics ----------------------------------------------------------------
def wilson(successes, n, z=1.959963984540054):
    """95 % Wilson score interval for a binomial proportion."""
    if n == 0:
        return None, None
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0., centre - half), min(1., centre + half)


def mcnemar_exact(only_a, only_b):
    """Exact two-sided McNemar p-value from the discordant pair counts."""
    n = only_a + only_b
    if n == 0:
        return 1.
    k = min(only_a, only_b)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2**n
    return min(1., 2 * tail)


def paired_comparison(rows, key, a, b, outcome="qualified"):
    """Compare variants a and b on throws they share. ``key`` lists the pairing columns."""
    left = {tuple(r[k] for k in key): int(r[outcome]) for r in rows if r["observer"] == a}
    right = {tuple(r[k] for k in key): int(r[outcome]) for r in rows if r["observer"] == b}
    common = sorted(set(left) & set(right))
    only_a = sum(left[k] and not right[k] for k in common)
    only_b = sum(right[k] and not left[k] for k in common)
    return dict(a=a, b=b, outcome=outcome, pairs=len(common),
                a_success=sum(left[k] for k in common), b_success=sum(right[k] for k in common),
                only_a=only_a, only_b=only_b, p_value=mcnemar_exact(only_a, only_b))
