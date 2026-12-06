"""Associate anonymous, delayed world-frame ball detections to ballistic tracks."""

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from controllers.ball_observer import BallEstimate


EPS = 1.e-9


@dataclass(frozen=True)
class DeliveredFrame:
    captured_s: float
    available_s: float
    # One local track identity per input point. This never names a projectile.
    matches: tuple[int | None, ...]
    forecasts: dict[int, BallEstimate]
    continued: tuple[int, ...] = ()


class BallTrack:
    def __init__(self, window):
        self.frames = deque(maxlen=window)
        self.first_observation = None
        self.first_estimate = None
        self.estimate = None
        self.motion = None
        self.times = None
        self.residual_m = 0.

    def update(self, capture_s, available_s, point, gravity, min_frames, noise_m):
        if self.first_observation is None:
            self.first_observation = (capture_s, point)
        self.frames.append((capture_s, point))
        if len(self.frames) < 2:
            return
        times = np.asarray([stamp for stamp, _ in self.frames]) - capture_s
        points = np.asarray([position for _, position in self.frames])
        linear = points - .5 * times[:, None]**2 * gravity
        centered = times - times.mean()
        velocity = centered @ linear / float(centered @ centered)
        position = linear.mean(axis=0) - times.mean() * velocity
        self.motion = BallEstimate(capture_s, position, velocity, gravity)
        self.times = times
        fitted = position + times[:, None] * velocity
        self.residual_m = float(np.sqrt(np.mean(np.sum((linear - fitted)**2, axis=1))))
        if (len(self.frames) < min_frames or np.linalg.norm(np.ptp(points, axis=0)) < .025
                or self.residual_m > max(.012, 3.5 * noise_m)):
            self.estimate = None
            return
        self.estimate = BallEstimate(available_s, *self.motion.at(available_s), gravity)
        if self.first_estimate is None:
            self.first_estimate = self.estimate

    def extrapolation_scale(self, age):
        times = self.times
        centered = times - times.mean()
        spread = float(np.sum(centered**2))
        return np.sqrt(1. + 1. / len(times) + (age - times.mean())**2 / spread)

    def association(self, stamp, noise_m, max_speed, *, sigma_width=4.5, gate_cap=.11):
        age = stamp - self.frames[-1][0]
        if self.motion is None:
            # One observation says nothing about direction; confirm through
            # later deliveries instead of treating it as a forecast.
            return self.frames[-1][1], .010 + max_speed * age, .18
        sigma = max(noise_m, self.residual_m / np.sqrt(3.), .002)
        gate = np.clip(sigma_width * sigma * self.extrapolation_scale(age) + .002 + .18 * age,
                       .018, gate_cap)
        return self.motion.at(stamp)[0], float(gate), .08 if self.estimate is None else 0.


class AnonymousBallTracker:
    """A camera-clock tracker with no interface for launcher state or object IDs."""

    def __init__(self, gravity, *, latency_s=.020, noise_m=.002, min_frames=4,
                 window=16, max_gap_s=.12, max_speed_m_s=9., max_tracks=32):
        gravity = np.asarray(gravity, dtype=float)
        if (gravity.shape != (3,) or not np.isfinite(gravity).all() or gravity[2] >= 0.
                or not np.isfinite([latency_s, noise_m, max_gap_s, max_speed_m_s]).all()
                or min(latency_s, noise_m) < 0. or max_gap_s <= 0. or max_speed_m_s <= 0.
                or not 2 <= min_frames <= window or max_tracks < 1):
            raise ValueError('Invalid anonymous ball tracker settings')
        self.gravity = gravity.copy()
        self.gravity.setflags(write=False)
        self.latency_s = latency_s
        self.noise_m = noise_m
        self.min_frames = min_frames
        self.window = window
        self.max_gap_s = max_gap_s
        self.max_speed_m_s = max_speed_m_s
        self.max_tracks = max_tracks
        self._tracks = {}
        self._next_id = 0
        self._pending = deque()
        self._last_capture = self._now = -np.inf

    def capture(self, timestamp, detections):
        points = np.asarray(detections, dtype=float)
        if points.shape == (0,):
            points = points.reshape(0, 3)
        if (not np.isfinite(timestamp) or timestamp <= self._last_capture
                or points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()):
            raise ValueError('Expected increasing camera times and finite Nx3 detections')
        self._last_capture = timestamp
        self._pending.append((timestamp, points.copy()))

    def advance(self, now):
        """Consume delivered frames and timestamp each result at the actual observation call."""
        if not np.isfinite(now) or now < self._now:
            raise ValueError('Tracker time must not run backwards')
        self._now = now
        delivered = []
        while self._pending and self._pending[0][0] + self.latency_s <= now + EPS:
            stamp, points = self._pending.popleft()
            delivered.append(self._update(stamp, now, points))
        self._expire(now - self.latency_s)
        return tuple(delivered)

    def ready_tracks(self):
        """Return a snapshot mapping local IDs to current observation-backed tracks."""
        return {key: track for key, track in self._tracks.items() if track.estimate is not None}

    def live_tracks(self):
        """Include tentative and temporarily invalidated tracks for identity bookkeeping."""
        return self._tracks.copy()

    def _expire(self, capture_s):
        self._tracks = {key: track for key, track in self._tracks.items()
                        if capture_s - track.frames[-1][0] <= self.max_gap_s + EPS}

    def _update(self, stamp, now, points):
        self._expire(stamp)
        order, points, matches = self._match(stamp, points)
        return self._commit(stamp, now, order, points, matches)

    def _match(self, stamp, points):
        order = np.lexsort(points.T[::-1])
        points = points[order]
        keys = list(self._tracks)
        matches = [None] * len(points)
        if keys and len(points):
            # Dummy matches let a track coast rather than steal a point outside its gate.
            costs = np.full((len(keys), len(points) + len(keys)), 1.)
            for row, key in enumerate(keys):
                position, gate, penalty = self._tracks[key].association(stamp, self.noise_m, self.max_speed_m_s)
                distance = np.linalg.norm(points - position, axis=1)
                costs[row, :len(points)] = np.where(distance <= gate, .80 * distance / gate + penalty, 2.)
            rows, columns = linear_sum_assignment(costs)
            for row, col in zip(rows, columns):
                if col < len(points) and costs[row, col] < 1.:
                    matches[col] = keys[row]

        return order, points, matches

    def _commit(self, stamp, now, order, points, matches):
        """Apply association results using the same fit, limits, and local IDs."""
        output = [None] * len(points)
        for index, (match, point) in enumerate(zip(matches, points, strict=True)):
            if match is None:
                if len(self._tracks) >= self.max_tracks:
                    continue
                match = self._next_id
                self._next_id += 1
                self._tracks[match] = BallTrack(self.window)
            self._tracks[match].update(stamp, now, point, self.gravity, self.min_frames, self.noise_m)
            output[order[index]] = match
        forecasts = {key: track.estimate for key, track in self.ready_tracks().items()}
        return DeliveredFrame(stamp, now, tuple(output), forecasts)
