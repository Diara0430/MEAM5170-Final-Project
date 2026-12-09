"""Wind-gated estimate for the rolling catch pipeline.

The rolling pipeline's observer (``StudyTrack``: 48-frame window, segmented flight fit) predicts
the ball with gravity only. Under steady wind or a gust the ball curves away from that forecast
and lands on the edge of the hand (``results/wind_rolling``).

``WindTrack`` keeps that estimate unchanged unless the same multiple-model test as
``WindGatedObserver`` accepts a constant-wind model: on the last ``window`` delivered frames,
gravity-only (M0) versus gravity + constant wind acceleration a_w (M1), likelihood ratio
(RSS0 - RSS1) / sigma^2 above the chi^2(3) 99 % quantile, and a_w fitted on the most recent
``short_window`` frames pointing the same way (so a gust that has ended is not extrapolated).
When accepted, the estimate becomes a ``DisturbedEstimate`` whose ``gravity`` is g + a_w, so the
arm filter's contact preview, the crossing times and the planner (``WindAwarePlanner``) all use
the curved trajectory. The test uses all of the last ``window`` frames and ignores the segmented
fit's calibration breaks: that fit reads wind curvature as a sequence of position jumps (a break
about every 0.2 s), which would leave too few frames to detect the wind. So a real camera
calibration jump (the ``corrected`` camera profile) could be mistaken for wind; this observer is
meant for the ``normal`` and ``noisy`` profiles.
Classical estimation only; no learning.
"""
import numpy as np

from controllers.disturbance_observer import DisturbedEstimate
from experiments.rolling_success import StudyTrack


class WindTrack(StudyTrack):
    def __init__(self, *args, window=40, short_window=16, threshold=11.34, **kwargs):
        super().__init__(*args, **kwargs)
        if not 2 <= short_window <= window or threshold <= 0:
            raise ValueError("Invalid window or test settings")
        self.wind_window, self.short_window, self.threshold = window, short_window, threshold
        self.wind_ticks = 0
        self.lr = None

    @staticmethod
    def _fit(dt, y, wind):
        columns = [np.ones_like(dt), dt] + ([.5 * dt * dt] if wind else [])
        a = np.column_stack(columns)
        x, *_ = np.linalg.lstsq(a, y, rcond=None)
        return a, x, float(((a @ x - y) ** 2).sum())

    def sample(self, now, position):
        estimate = super().sample(now, position)
        if estimate is None:
            return None
        frames = list(self.frames)[-self.wind_window:]
        if len(frames) < self.short_window + 4:
            return estimate
        dt = np.array([t - now for t, _ in frames])
        y = np.array([p for _, p in frames]) - .5 * dt[:, None] ** 2 * self.gravity
        _, _, rss0 = self._fit(dt, y, False)
        a1, x1, rss1 = self._fit(dt, y, True)
        r = self.noise_m ** 2
        self.lr = (rss0 - rss1) / r
        wind = x1[2]
        if self.lr <= self.threshold:
            return estimate
        recent = slice(-self.short_window, None)
        _, x_recent, _ = self._fit(dt[recent], y[recent], True)
        if x_recent[2] @ wind <= .5 * (wind @ wind):
            return estimate
        self.wind_ticks += 1
        self.estimate = DisturbedEstimate(now, x1[0], x1[1], self.gravity + wind, wind.copy(),
                                          r * np.linalg.inv(a1.T @ a1), True)
        return self.estimate


class WindAwarePlanner:
    """Mixin for a ``CatchingMPC`` subclass with ``self.observer``: predict the ball in the MPC
    with the observer's current g + a_w (gravity only when no wind is detected)."""

    @property
    def ball_acceleration(self):
        estimate = getattr(self.observer, "estimate", None)
        return None if estimate is None else estimate.gravity


def best_effort(mixin, tolerance):
    """Planner mixin adding ``CatchingMPC``'s best-effort fallback to the rolling planners.

    When the planner returns no intercept (every candidate violates the 5 mm terminal bound),
    the terminal position becomes a cost within ``tolerance`` (m) on the three longest horizons,
    as in ``CatchingMPC(fallback_tolerance=...)`` (``results/wind_catch``, section 3). After a
    gust the remaining shift often cannot be removed within the arm's limits, so without it the
    planner issues no plan in the last 0.2-0.4 s before contact (``results/wind_rolling``).
    The rolling planners override ``solve``, so the relaxed solve calls ``CatchingMPC.solve``
    directly; it is skipped while a timing rule holds a locked target.
    """
    from controllers.catching_mpc import CatchingMPC

    if not (np.isfinite(tolerance) and tolerance > .005):
        raise ValueError("tolerance must exceed the 5 mm terminal bound")

    def solve(self, data, p, v, now, previous, durations=None, **kwargs):
        best, info = super(cls, self).solve(data, p, v, now, previous, durations, **kwargs)
        if (best is None and not kwargs and durations is not None and len(durations)
                and getattr(self, "anchor", None) is None):
            self.fallback_tolerance = float(tolerance)
            try:
                best, _ = CatchingMPC.solve(self, data, p, v, now, previous, sorted(durations)[-3:],
                                            _relaxed=True)
            finally:
                self.fallback_tolerance = None
            if best is not None:
                best.fallback = True
                self.rejections["fallback_used"] += 1
                info = dict(info, fallback=1)
        return best, info

    cls = type(f"BestEffort{int(round(1000*tolerance))}mm", (mixin,) if mixin is not None else (object,),
               {"solve": solve})
    return cls
