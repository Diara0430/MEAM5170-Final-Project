"""Fit an unoriented long axis to delayed, noisy synthetic camera samples."""

from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

from controllers.box_rotation import as_wxyz, from_wxyz


class AxisTrack:
    """Track motion of a rotationally symmetric object without observing its roll."""

    def __init__(self, rng, latency_s, noise_deg):
        self.rng = rng
        self.latency_s = latency_s
        self.noise_rad = np.deg2rad(noise_deg)
        self.pending = deque()
        self.frames = deque(maxlen=7)
        self.axis = self.rate = self.reference_time = None

    def sample(self, now, quaternion):
        axis = from_wxyz(quaternion).as_matrix()[:, 2]
        noise = Rotation.from_rotvec(self.rng.normal(0., self.noise_rad, 3))
        self.pending.append((now, noise.apply(axis)))
        while self.pending and self.pending[0][0] + self.latency_s <= now + 1.e-9:
            stamp, observed = self.pending.popleft()
            sign = (self.frames[-1][1] @ observed if self.frames
                    else observed[np.argmax(np.abs(observed))])
            self.frames.append((stamp, observed if sign >= 0. else -observed))
        if len(self.frames) < 3 or self.frames[-1][0] == self.reference_time:
            return

        reference_time, reference = self.frames[-1]
        times = np.array([stamp - reference_time for stamp, _ in self.frames])
        offsets = np.array([axis for _, axis in self.frames])
        crosses = np.cross(reference, offsets)
        lengths = np.linalg.norm(crosses, axis=1)
        angles = np.arctan2(lengths, offsets @ reference)
        offsets = crosses * np.divide(angles, lengths, out=np.ones_like(angles), where=lengths > 1.e-9)[:, None]
        centered = times - times.mean()
        self.rate = (centered @ offsets) / (centered @ centered)
        intercept = offsets.mean(axis=0) - times.mean() * self.rate
        self.axis = Rotation.from_rotvec(intercept).apply(reference)
        self.reference_time = reference_time

    def at(self, when):
        if self.axis is None:
            return None
        return Rotation.from_rotvec((when - self.reference_time) * self.rate).apply(self.axis)

    def write(self, data, when):
        axis = self.at(when)
        if axis is None:
            return
        # Axial symmetry lets the proxy use either direction on the observed line.
        # Choose the upper hemisphere so the rotation from local z is well defined.
        x, y, z = axis if axis[2] >= 0. else -axis
        rotation = Rotation.from_quat([-y, x, 0., 1. + z])
        angular = self.rate - (self.rate @ axis) * axis
        flight = data.joint('flight')
        flight.qpos[3:] = as_wxyz(rotation)
        flight.qvel[3:] = rotation.inv().apply(angular)
