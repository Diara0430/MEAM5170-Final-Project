"""Disturbance-aware estimators for the delayed ball position sensor (SI units).

``WindGatedObserver`` (recommended): gravity-only least squares unless a windowed
likelihood-ratio test finds a persistent wind; never worse than the original fit in calm air.
``DisturbanceObserver``: Kalman filter described below. In calm air its extra acceleration
state roughly doubles the 200 ms forecast error, and it extrapolates a gust that has already
ended, so it is kept as a comparison.

Kalman filter for a delayed ball position sensor with an unknown, slowly varying
world-frame disturbance acceleration (SI units).

State per axis: [position, velocity, a_w], where a_w is a random walk added to the known
gravity. A windowed NIS (normalized innovation squared) test detects a sudden gust and
inflates the process noise on a_w for a short time so the estimate reacts quickly, while
staying quiet (and low-variance) during clean flight. Only delivered, time-stamped
measurements are used. No ground truth is read.

The result extends ``BallEstimate``: ``gravity`` holds ``g + a_w``, so ``at()``,
``descending_crossing()`` and ``crossing_durations()`` work unchanged and predict with the
estimated disturbance. ``covariance`` is the 3x3 per-axis [p, v, a_w] covariance (shared
by the three axes), which can feed chance-constraint or reachable-set margins.
"""
from collections import deque
from dataclasses import dataclass, field

import numpy as np

try:  # works both as part of the package and when this file is run alone
    from controllers.ball_observer import BallEstimate, BallObserver
except ImportError:  # pragma: no cover
    from ball_observer import BallEstimate, BallObserver


@dataclass(frozen=True)
class DisturbedEstimate(BallEstimate):
    disturbance: np.ndarray = field(default_factory=lambda: np.zeros(3))
    covariance: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))
    gust_detected: bool = False

    def position_std_at(self, time):
        """1-sigma position uncertainty (per axis) when predicting to ``time``."""
        dt = time - self.time
        phi = np.array([[1, dt, .5 * dt * dt], [0, 1, dt], [0, 0, 1]])
        return float(np.sqrt((phi @ self.covariance @ phi.T)[0, 0]))

    def descending_crossing(self, height):
        # An upward gust estimate larger than gravity has no descending root.
        if self.gravity[2] > -1.:
            return None
        return super().descending_crossing(height)


class DisturbanceObserver:
    """Drop-in alternative to ``BallObserver`` with the same ``sample(now, position)`` call."""

    CHI2_99 = {3: 11.34, 6: 16.81, 9: 21.67, 12: 26.22, 15: 30.58}

    def __init__(self, gravity, seed, noise_m=.002, latency_s=.020, min_frames=4,
                 q_quiet=.05, q_gust=400., prior_acc_std=1., nis_window=4,
                 gust_hold_s=.12, window=16):
        self.gravity = np.array(gravity, dtype=float)
        if (self.gravity.shape != (3,) or not np.isfinite(self.gravity).all()
                or self.gravity[2] >= 0 or noise_m <= 0 or latency_s < 0
                or min_frames < 2 or window < 2 or nis_window not in (1, 2, 3, 4, 5)):
            raise ValueError("Invalid camera or ballistic model settings")
        self.rng = np.random.default_rng(seed)
        self.noise_m, self.latency_s, self.min_frames = noise_m, latency_s, min_frames
        self.q_quiet, self.q_gust, self.prior_acc_std = q_quiet, q_gust, prior_acc_std
        self.threshold = self.CHI2_99[3 * nis_window]
        self.nis = deque(maxlen=nis_window)
        self.gust_hold_s = gust_hold_s
        self.pending = deque()
        self.init_frames = []
        self.delivered = 0
        self.frames = deque(maxlen=window)   # delivered (time, measurement), as in BallObserver
        self.x = None            # (3 states, 3 axes)
        self.P = None            # 3x3, shared by the axes
        self.t = None            # time of the filter state
        self.last_time = -np.inf
        self.gust_until = -np.inf
        self.gust_count = 0
        self.first_detection_time = None
        self.estimate = None
        self.first_estimate = None

    # --- filter pieces -------------------------------------------------------------
    @staticmethod
    def _phi(dt):
        return np.array([[1, dt, .5 * dt * dt], [0, 1, dt], [0, 0, 1]])

    @staticmethod
    def _q(dt, q):
        return q * np.array([[dt**5 / 20, dt**4 / 8, dt**3 / 6],
                             [dt**4 / 8, dt**3 / 3, dt**2 / 2],
                             [dt**3 / 6, dt**2 / 2, dt]])

    def _propagate(self, dt, q):
        phi = self._phi(dt)
        self.x = phi @ self.x
        self.x[0] += .5 * dt * dt * self.gravity
        self.x[1] += dt * self.gravity
        self.P = phi @ self.P @ phi.T + self._q(dt, q)

    def _initialise(self):
        (t0, p0), (t1, p1) = self.init_frames[-2:]
        dt = t1 - t0
        r = self.noise_m**2
        # gravity-corrected backward difference: v(t1) = (p1 - p0)/dt + g*dt/2
        v = (p1 - p0) / dt + .5 * dt * self.gravity
        self.x = np.vstack([p1, v, np.zeros(3)])
        self.P = np.diag([r, 2 * r / dt**2, self.prior_acc_std**2])
        self.P[0, 1] = self.P[1, 0] = r / dt
        self.t = t1

    def _update(self, t, z):
        gusting = t < self.gust_until
        self._propagate(t - self.t, self.q_gust if gusting else self.q_quiet)
        self.t = t
        r = self.noise_m**2
        s = self.P[0, 0] + r
        k = self.P[:, 0] / s
        nu = z - self.x[0]
        self.x = self.x + np.outer(k, nu)
        self.P = self.P - np.outer(k, self.P[0])
        self.P = .5 * (self.P + self.P.T)
        self.nis.append(float(nu @ nu) / s)
        if len(self.nis) == self.nis.maxlen and sum(self.nis) > self.threshold:
            if t >= self.gust_until:
                self.gust_count += 1
                if self.first_detection_time is None:
                    self.first_detection_time = t
            self.gust_until = t + self.gust_hold_s
            self.nis.clear()

    # --- public API ----------------------------------------------------------------
    def sample(self, now, position):
        if now <= self.last_time:
            raise ValueError("Camera timestamps must increase")
        self.last_time = now
        measured = np.asarray(position, dtype=float) + self.rng.normal(0, self.noise_m, 3)
        self.pending.append((now, measured))
        while self.pending and self.pending[0][0] + self.latency_s <= now + 1e-9:
            t, z = self.pending.popleft()
            self.frames.append((t, z))
            self.delivered += 1
            if self.x is None:
                # Start filtering from the first two frames; no data are discarded.
                self.init_frames.append((t, z))
                if len(self.init_frames) == 2:
                    self._initialise()
            else:
                self._update(t, z)
        if self.x is None or self.delivered < self.min_frames:
            return None
        saved = (self.x.copy(), self.P.copy(), self.t)
        gusting = now < self.gust_until
        self._propagate(now - self.t, self.q_gust if gusting else self.q_quiet)
        p, v, a = self.x
        self.estimate = DisturbedEstimate(now, p.copy(), v.copy(), self.gravity + a,
                                          a.copy(), self.P.copy(), bool(gusting))
        self.x, self.P, self.t = saved
        if self.first_estimate is None:
            self.first_estimate = self.estimate
        return self.estimate


class WindGatedObserver:
    """Gravity-only fit by default; switch to a constant-wind model only when the data say so.

    Two least-squares models on the same delayed frames (multiple-model hypothesis test):
      M0  gravity only, on the most recent ``short_window`` frames (identical to BallObserver)
      M1  gravity + constant wind acceleration a_w, on the last ``window`` frames
    M1 is used when (i) the likelihood-ratio statistic (RSS0 - RSS1) / sigma^2 on the long
    window exceeds the chi^2(3) quantile ``threshold`` and (ii) a_w fitted on the recent short
    window still points the same way (a_recent . a_w > 0.5 |a_w|^2), so a gust that has
    already ended is not extrapolated. Calm flight keeps the original estimate exactly.
    """

    def __init__(self, gravity, seed, noise_m=.002, latency_s=.020, min_frames=8,
                 short_window=16, window=40, threshold=11.34):
        if not 2 <= min_frames <= short_window <= window or threshold <= 0:
            raise ValueError("Invalid window or test settings")
        self.base = BallObserver(gravity, seed, noise_m=noise_m, latency_s=latency_s,
                                 min_frames=min_frames, window=window)
        self.gravity = self.base.gravity
        self.noise_m = noise_m
        self.short_window = short_window
        self.threshold = threshold
        self.estimate = None
        self.first_estimate = None
        self.wind_ticks = 0
        self.lr = None

    @property
    def frames(self):
        return self.base.frames

    @staticmethod
    def _fit(dt, y, wind):
        columns = [np.ones_like(dt), dt] + ([.5 * dt * dt] if wind else [])
        a = np.column_stack(columns)
        x, *_ = np.linalg.lstsq(a, y, rcond=None)
        return a, x, float(((a @ x - y) ** 2).sum())

    def sample(self, now, position):
        if self.base.sample(now, position) is None:
            return None
        dt = np.array([t - now for t, _ in self.base.frames])
        y = np.array([p for _, p in self.base.frames]) - .5 * dt[:, None] ** 2 * self.gravity
        recent = slice(-min(self.short_window, len(dt)), None)
        a0, x0, _ = self._fit(dt[recent], y[recent], False)
        r = self.noise_m ** 2
        cov0 = r * np.linalg.inv(a0.T @ a0)
        covariance = np.zeros((3, 3))
        covariance[:2, :2] = cov0
        estimate = DisturbedEstimate(now, x0[0], x0[1], self.gravity.copy(), np.zeros(3), covariance, False)
        _, _, rss0 = self._fit(dt, y, False)
        a1, x1, rss1 = self._fit(dt, y, True)
        self.lr = (rss0 - rss1) / r
        wind = x1[2]
        if self.lr > self.threshold:
            _, x_recent, _ = self._fit(dt[recent], y[recent], True)
            if x_recent[2] @ wind > .5 * (wind @ wind):
                self.wind_ticks += 1
                estimate = DisturbedEstimate(now, x1[0], x1[1], self.gravity + wind, wind.copy(),
                                             r * np.linalg.inv(a1.T @ a1), True)
        self.estimate = estimate
        if self.first_estimate is None:
            self.first_estimate = estimate
        return estimate
