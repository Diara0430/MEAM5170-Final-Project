"""Archived arc-catch calibration for the independent mobile robots.

Both palms share the same base orientation. Signed horizontal incoming
velocity in those aligned axes captures which side of the hand the ball
approaches. A regularized logistic regression predicts a seven-axis qualified
hold from those two components of the camera estimate. It is only a ranking
signal for feasible interception offers.

Calibration used 823 assigned, pre-contact camera replays across 414 distinct
trajectories and 36 seeds. Physical trajectories received equal total weight
across policies. AUC was 0.701 when holding out one seed, and 0.650 to 0.739
across the three individual archive suites when holding out an entire suite.
"""

from math import exp, hypot, isfinite


# Log odds for vx and vy measured in m/s. See work/calibrate_two_cart_grasp.py.
_INTERCEPT = -.9719351
_VX_COEFFICIENT = -1.1584674
_VY_COEFFICIENT = 1.3055747
NEUTRAL_QUALITY = 1. / (1. + exp(-_INTERCEPT))


def qualified_catch_probability(estimate, offer):
    """Estimate the quality of an already feasible, observed interception."""
    if offer.mode != 'arc':
        return NEUTRAL_QUALITY
    _, (vx, vy, vz) = estimate.at(offer.hit)
    if not all(map(isfinite, (vx, vy, vz))):
        return NEUTRAL_QUALITY

    speed = hypot(vx, vy)
    # Fade the effect outside the archived arc envelope, which was roughly
    # 0.31–0.89 m/s horizontal and 2.25–5.59 m/s downward.
    support = max(0., min(1., (1.15 - speed) / .25, (-vz - 1.70) / .55, (6.45 + vz) / .85))
    log_odds = _INTERCEPT + support * (_VX_COEFFICIENT * vx + _VY_COEFFICIENT * vy)
    return 1. / (1. + exp(-log_odds))
