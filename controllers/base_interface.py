"""Hand-off signal from the arm-and-hand catcher to a mobile base (no learning).

The arm-only controller catches when the intercept lies within roughly 15 cm (horizontally) of the
arm's home capture point: steady wind shifting the catch point 5-15 cm is still caught, strong wind
shifting it 25-40 cm never is (``results/wind_catch``, ``results/wind_rolling``). A base should
therefore move only by the part of the predicted horizontal offset beyond that radius, and arrive
before the predicted crossing time.

``base_request`` turns the current flight estimate (any object with ``descending_crossing`` and
``at``, e.g. ``BallObserver.estimate``, ``WindTrack`` estimates) into such a request, in the arm
base frame (world frame of this scene, whose origin is the arm base). The radius is an empirical
boundary from the arm-only studies, not a validated base controller.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BaseRequest:
    crossing_time: float          # s, predicted time the object reaches the capture height
    crossing_point: np.ndarray    # m, predicted object position then (arm base frame)
    offset: np.ndarray            # m, horizontal offset of that point from the home capture point
    displacement: np.ndarray      # m, requested horizontal base motion (zero inside the radius)

    @property
    def needed(self):
        return bool(np.any(self.displacement))


def base_request(estimate, home_center, *, radius=.15):
    """Base motion needed so the predicted intercept falls within ``radius`` of ``home_center``.

    Returns None when there is no estimate or the object never descends through the home
    capture height."""
    if estimate is None:
        return None
    if radius <= 0:
        raise ValueError("radius must be positive")
    home_center = np.asarray(home_center, float)
    when = estimate.descending_crossing(float(home_center[2]))
    if when is None:
        return None
    point, _ = estimate.at(when)
    offset = np.array([point[0] - home_center[0], point[1] - home_center[1], 0.])
    distance = float(np.linalg.norm(offset))
    excess = max(0., distance - radius)
    displacement = offset / distance * excess if excess > 0 else np.zeros(3)
    return BaseRequest(float(when), np.asarray(point, float), offset, displacement)
