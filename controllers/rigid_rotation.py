"""Torque-free rotation forecast for a thrown rigid body with known inertia.

``RotationTrack`` extrapolates the fitted body rate as constant. That is exact only for a
sphere or a spin about a principal axis. For an object with three different principal
inertias the body rate changes along the flight (Euler's equations), and a spin near the
intermediate axis flips over (tennis-racket effect).

In free flight gravity exerts no torque about the centre of mass (drag is ignored, as in
the simulator), so the world-frame angular momentum L = R I w is constant. Given the
fitted orientation R0 and body rate w0 at the reference time, the forecast integrates

    dR/dt = R [w]x,   w = I^-1 R^T L

with a midpoint exponential-map step. Only the delayed, noisy orientation frames and the
object's inertia tensor (a known object model, like known gravity) are used.
Public quaternions use MuJoCo wxyz; angular velocities are body-frame, as in MuJoCo.
"""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from controllers.box_rotation import RotationTrack


def body_inertia(model, body="projectile"):
    """Inertia tensor about the centre of mass, in the body frame."""
    b = model.body(body)
    frame = Rotation.from_quat(np.roll(b.iquat, -1)).as_matrix()
    return frame @ np.diag(b.inertia) @ frame.T


def _exp(w):
    """Rotation matrix exp([w]x) (Rodrigues)."""
    angle = float(np.sqrt(w @ w))
    if angle < 1e-12:
        return np.eye(3)
    k = w / angle
    K = np.array([[0., -k[2], k[1]], [k[2], 0., -k[0]], [-k[1], k[0], 0.]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


class TorqueFreeTrack(RotationTrack):
    """Same measurements and fit as ``RotationTrack``; forecasts with Euler's equations."""

    def __init__(self, rng, latency, noise_deg, inertia, step=.01, precompute_s=1.3):
        # 10 ms midpoint steps: ~0.3 deg integration error over 1 s at 10 rad/s, far below the
        # rate-fit error, and ~1.5 ms per new 1 s forecast.
        super().__init__(rng, latency, noise_deg)
        self.inertia = np.asarray(inertia, dtype=float)
        self.inverse = np.linalg.inv(self.inertia)
        self.step = step
        self.precompute_s = precompute_s
        self._key = None
        self._grid = None   # [(time offset, R)] for forward steps from the reference
        self._back = None
        self._momentum = None

    def sample(self, now, quaternion):
        """Fit as ``RotationTrack``, then integrate the forecast once per new estimate.

        This runs in the estimator at camera rate, like the position fit, so planner calls
        (inside the 20 ms MPC budget) only read the cached grid. Computing it lazily inside
        the MPC caused deadline overruns whose occurrence depends on CPU load, which made
        repeated runs of the same throw disagree."""
        super().sample(now, quaternion)
        if self.reference is not None and self._key != self.reference_time:
            self._matrix(self.reference_time + self.precompute_s)

    def _reset(self):
        R0 = self.reference.as_matrix()
        self._momentum = R0 @ self.inertia @ self.rate
        self._grid = [(0., R0)]
        self._back = [(0., R0)]
        self._key = self.reference_time

    def _advance(self, R, dt):
        w = self.inverse @ (R.T @ self._momentum)
        half = R @ _exp(.5 * dt * w)
        w_mid = self.inverse @ (half.T @ self._momentum)
        return R @ _exp(dt * w_mid)

    def _matrix(self, when):
        if self.reference is None:
            return None
        if self._key != self.reference_time:
            self._reset()
        offset = when - self.reference_time
        grid = self._grid if offset >= 0 else self._back
        step = self.step if offset >= 0 else -self.step
        while abs(grid[-1][0]) + self.step <= abs(offset) + 1e-12:
            t, R = grid[-1]
            grid.append((t + step, self._advance(R, step)))
        index = min(int(abs(offset) / self.step + 1e-9), len(grid) - 1)
        t, R = grid[index]
        return self._advance(R, offset - t) if abs(offset - t) > 1e-12 else R

    def at(self, when):
        R = self._matrix(when)
        return None if R is None else Rotation.from_matrix(R)

    def rate_at(self, when):
        R = self._matrix(when)
        return None if R is None else self.inverse @ (R.T @ self._momentum)

    def write(self, data, when):
        R = self._matrix(when)
        if R is not None:
            flight = data.joint("flight")
            flight.qpos[3:] = np.roll(Rotation.from_matrix(R).as_quat(), 1)
            flight.qvel[3:] = self.inverse @ (R.T @ self._momentum)


def _geom_support(model, gid, u):
    """Support h(u) = max over the geom of u . x, with u in the geom frame (from its centre)."""
    size = model.geom_size[gid]
    kind = model.geom_type[gid]
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return size[0]
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        return float(np.abs(u) @ size)
    if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        return float(np.linalg.norm(size * u))
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return float(size[0] * np.hypot(u[0], u[1]) + size[1] * abs(u[2]))
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[gid]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        return float(np.max(model.mesh_vert[start:start + count] @ u))
    raise ValueError("Unsupported projectile geometry")


class SupportExtent:
    """Shift the planned intercept by the object's support distance toward the palm.

    Generalises ``BoxExtent`` to any convex projectile: with the forecast orientation R at
    the intercept time, the surface facing the palm (direction -n from the centre) is
    h(-n) = max_x (-n) . (R x) away from the centre. The baseline plans for a 25 mm ball,
    so the centre target moves by (h - 0.025) along n, as in ``BoxExtent``."""

    def __init__(self, model, observer, nominal_radius=.025):
        self.model = model
        self.gid = model.geom("projectile").id
        self.geom_pos = model.geom_pos[self.gid].copy()
        self.geom_rot = Rotation.from_quat(np.roll(model.geom_quat[self.gid], -1)).as_matrix()
        self.track = observer.preview_rotation
        self.nominal_radius = nominal_radius
        self.deliveries = 0
        self.shifts = []

    def support(self, rotation, direction):
        u_body = rotation.inv().apply(direction)
        return _geom_support(self.model, self.gid, self.geom_rot.T @ u_body) + float(u_body @ self.geom_pos)

    def adjust_target(self, point, normal, stamp):
        rotation = None if self.track is None else self.track.at(stamp)
        if rotation is None:
            return point
        shift = self.support(rotation, -np.asarray(normal, float)) - self.nominal_radius
        self.shifts.append(shift)
        return point + shift * normal

    def choose(self, data, now, first, second, deadline):
        return first

    def applied(self, plan):
        self.deliveries += 1

    def summary(self):
        return {"extent_plans": self.deliveries,
                "median_support_shift_mm": 1000 * float(np.median(self.shifts)) if self.shifts else None}


class InPalmShift(SupportExtent):
    """``SupportExtent`` plus a pose-based shift of the landing point along the palm.

    Scanned objects that are lost mostly come to rest near the palm heel (palm -x), out of the
    fingers' reach, or hit the heel edge with their trailing end (``results/scanned``). With the
    forecast orientation R at the intercept time, the object's extent towards the heel is
    h_heel = h(-x_palm). When it exceeds ``reference`` (the 25 mm ball the hand was designed for)
    the palm is placed so the object centre lands ``gain * (h_heel - reference)`` further towards
    the fingers, capped at ``limit`` (15 mm: larger fixed shifts were worse on DEV objects).
    Uses only the forecast pose and the known object model."""

    uses_orientation = True

    def __init__(self, model, observer, *, reference=.025, gain=1., limit=.015, **kwargs):
        super().__init__(model, observer, **kwargs)
        if not (reference > 0 and gain > 0 and limit > 0):
            raise ValueError("Positive shift parameters required")
        self.reference, self.gain, self.limit = reference, gain, limit
        self.palm_shifts = []

    def adjust_target(self, point, normal, stamp, orientation=None):
        point = super().adjust_target(point, normal, stamp)
        rotation = None if self.track is None else self.track.at(stamp)
        if rotation is None or orientation is None:
            return point
        toward_fingers = np.asarray(orientation, float)[:, 0]
        heel = self.support(rotation, -toward_fingers)
        shift = float(np.clip(self.gain * (heel - self.reference), 0., self.limit))
        self.palm_shifts.append(shift)
        # Bring the palm's capture point ``shift`` behind the object centre, so the object lands
        # that far towards the fingers (as a capture offset of +shift along palm x would).
        return point - shift * toward_fingers

    def summary(self):
        return dict(super().summary(),
                    median_palm_shift_mm=1000 * float(np.median(self.palm_shifts)) if self.palm_shifts else None)
