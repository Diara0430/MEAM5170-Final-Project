"""Recover a reserved ball after one missed camera frame when association is unique."""

from dataclasses import replace

import numpy as np

from controllers.anonymous_ball_tracker import EPS, AnonymousBallTracker


SIGMA_WIDTH = 6.
MAX_INNOVATION_M = .060


class ReservedBallContinuity(AnonymousBallTracker):
    """Allow one recovery per reservation using camera data and local track IDs."""

    def __init__(self, *args, camera_period_s, **kwargs):
        super().__init__(*args, **kwargs)
        if not np.isfinite(camera_period_s) or camera_period_s <= 0.:
            raise ValueError('Camera period must be positive')
        self.camera_period_s = camera_period_s
        self._reservations = set()
        self._recovered = set()

    def set_reservations(self, local_ids):
        self._reservations = set(local_ids)
        self._recovered.intersection_update(self._reservations)

    def _update(self, stamp, now, points):
        self._expire(stamp)
        order, points, matches = self._match(stamp, points)
        recovered = self._recover(stamp, points, matches)
        frame = self._commit(stamp, now, order, points, matches)
        return replace(frame, continued=recovered) if recovered else frame

    def _recover(self, stamp, points, matches):
        eligible = self._reservations.difference(self._recovered, matches) & self._tracks.keys()
        if not eligible or not len(points):
            return ()

        plausibility = np.zeros(len(points), dtype=int)
        near_reservations = {}
        for key, track in self._tracks.items():
            prediction, original_gate, _ = track.association(stamp, self.noise_m, self.max_speed_m_s)
            distance = np.linalg.norm(points - prediction, axis=1)
            age = stamp - track.frames[-1][0]
            single_miss = track.estimate is not None and abs(age - 2. * self.camera_period_s) <= EPS
            wide_gate = original_gate
            if single_miss:
                _, extension, _ = track.association(stamp, self.noise_m, self.max_speed_m_s,
                                                    sigma_width=SIGMA_WIDTH, gate_cap=MAX_INNOVATION_M)
                wide_gate = max(wide_gate, extension)

            # Count competing points and tracks even if the ordinary matching
            # already used them. Other coasting tracks get the same ambiguity
            # envelope without being eligible for the recovery themselves.
            nearby = distance <= wide_gate
            plausibility += nearby
            if key in eligible and wide_gate > original_gate and np.count_nonzero(nearby) == 1:
                index = int(np.flatnonzero(nearby)[0])
                if distance[index] > original_gate:
                    near_reservations[key] = (index, distance[index], age)

        recovered = []
        for key, (index, innovation, age) in near_reservations.items():
            if matches[index] is not None or plausibility[index] != 1:
                continue
            track = self._tracks[key]
            count = len(track.frames)
            # Recursive least squares gives the new squared residual after
            # adding a point. When the full window evicts its oldest sample,
            # using the untrimmed RSS is conservative at the new sample count.
            rss = count * track.residual_m**2 + (innovation / track.extrapolation_scale(age))**2
            residual_limit = max(.012, 3.5 * self.noise_m)
            if rss <= min(count + 1, self.window) * residual_limit**2:
                matches[index] = key
                recovered.append(key)
        self._recovered.update(recovered)
        return tuple(recovered)
