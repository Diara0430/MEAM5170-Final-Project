"""Estimate a held sphere from completed-step touch for the experimental LEAP cage."""

from dataclasses import dataclass
from itertools import combinations
from time import perf_counter

import mujoco
import numpy as np

from controllers.contact_closure import ContactClosure
from controllers.sphere_cage import SphereCageClosure
from controllers import timing


MIN_LOAD_N = .02  # ContactClosure's existing load threshold.
WEIGHT_CAP_N = .20
CENTER_INLIER_M = .006
MAX_ESTIMATE_AGE_S = .004
CLOCK_TOLERANCE_S = 1.e-9


@dataclass(frozen=True)
class TouchPoint:
    group: int
    point_m: np.ndarray
    inward_normal: np.ndarray
    load_n: float


@dataclass(frozen=True)
class SphereEstimate:
    available_s: float
    center_m: np.ndarray

    def fresh_at(self, now):
        return -CLOCK_TOLERANCE_S <= now - self.available_s <= MAX_ESTIMATE_AGE_S + CLOCK_TOLERANCE_S


def estimate_center(touches, radius_m):
    """A loaded touch point plus one radius along its inward normal estimates a center."""
    if not np.isfinite(radius_m) or radius_m <= 0.:
        raise ValueError('Sphere radius must be positive and finite')
    candidates, weights = [], []
    for touch in touches:
        norm = np.linalg.norm(touch.inward_normal)
        if (not np.isfinite(touch.load_n) or touch.load_n < MIN_LOAD_N or norm <= 1.e-12
                or not np.isfinite(norm) or not np.isfinite(touch.point_m).all()):
            continue
        candidates.append(touch.point_m + radius_m * touch.inward_normal / norm)
        weights.append(min(touch.load_n, WEIGHT_CAP_N))
    if not candidates:
        return None
    candidates = np.asarray(candidates)
    median = np.median(candidates, axis=0)
    inliers = np.linalg.norm(candidates - median, axis=1) <= CENTER_INLIER_M
    if 2 * np.count_nonzero(inliers) <= len(candidates):
        return None
    return np.average(candidates[inliers], weights=np.asarray(weights)[inliers], axis=0)


def opposed_about(touches, center):
    """Match ContactClosure's different-group, opposite-lever and normal-angle rules."""
    return any(a.group != b.group and (a.point_m - center) @ (b.point_m - center) < 0.
               and a.inward_normal @ b.inward_normal < -.5 for a, b in combinations(touches, 2))


class TactileSphereSupport(ContactClosure):
    def __init__(self, model, hand, max_delay_s=None):
        super().__init__(model, hand, max_delay_s=max_delay_s)
        geom = model.geom(self.projectile)
        if geom.type[0] != mujoco.mjtGeom.mjGEOM_SPHERE or np.linalg.norm(geom.pos) > 1.e-12:
            raise ValueError('Tactile sphere support requires a centered sphere geometry')
        self.radius_m = float(geom.size[0])
        self.estimate = None
        self.observations = self.valid_estimates = 0

    def observe(self, model, data):
        self.loaded.clear()
        points = []
        force = np.empty(6)
        for i, contact in enumerate(data.contact):
            if self.projectile not in (contact.geom1, contact.geom2) or contact.efc_address < 0:
                continue
            ball_second = contact.geom2 == self.projectile
            group = self.group.get(contact.geom1 if ball_second else contact.geom2)
            if group is None:
                continue
            mujoco.mj_contactForce(model, data, i, force)
            if not np.isfinite(force[0]) or force[0] < MIN_LOAD_N:
                continue
            self.loaded.add(group)
            normal = (1. if ball_second else -1.) * contact.frame[:3]
            points.append(TouchPoint(group, contact.pos.copy(), normal, float(force[0])))

        center = estimate_center(points, self.radius_m)
        self.observations += 1
        self.valid_estimates += int(center is not None)
        self.estimate = None if center is None else SphereEstimate(float(data.time), center)
        opposed = center is not None and opposed_about(points, center)
        self.opposed_time = self.opposed_time + self.dt if opposed else 0.
        self.holding = self.opposed_time + 1e-12 >= .006


class TactileSphereMixin:
    """Place before a SphereCageClosure subclass to replace its two center queries."""

    def __init__(self, model, hand, *args, **kwargs):
        super().__init__(model, hand, *args, **kwargs)
        max_delay = self.support.max_delay_s
        self.support = TactileSphereSupport(model, hand, max_delay_s=None if np.isinf(max_delay) else max_delay)
        flight = model.joint('flight')
        if (flight.type[0] != mujoco.mjtJoint.mjJNT_FREE
                or model.geom_bodyid[self.support.projectile] != flight.bodyid[0]):
            raise ValueError('The tactile proxy expects the sphere on the flight free joint')
        self._sphere_qadr = int(flight.qposadr[0])
        self._sphere_proxy = mujoco.MjData(model)
        self._ik_requests = self._ik_no_estimate = self._ik_timed_out = 0

    def plan(self, model, data):
        self._ik_requests += 1
        now = float(data.time)
        estimate = self.support.estimate
        if estimate is None or not estimate.fresh_at(now):
            self._ik_no_estimate += 1
            return None, dict(plan_called=0, plan_failed=0, plan_overrun=0, plan_ms=0.,
                              gap_mm=0., collision_rejections=0, tactile_center_status='unavailable')

        start = perf_counter()
        proxy = self._sphere_proxy
        q = self._sphere_qadr
        proxy.time = now
        # The inherited IK only uses qpos and starts its own static probe. The
        # active sphere's real pose/velocity are never copied into this input.
        proxy.qpos[:q] = data.qpos[:q]
        proxy.qpos[q:q + 3] = estimate.center_m
        proxy.qpos[q + 3:q + 7] = (1., 0., 0., 0.)  # Orientation cannot affect spherical geometry.
        proxy.qpos[q + 7:] = data.qpos[q + 7:]
        proxy.qvel[:] = 0.  # The stock IK is geometric and already zeroes all velocities.
        goal, info = super().plan(model, proxy)
        wall = perf_counter() - start
        info.update(tactile_center_status='estimated', tactile_center_age_ms=1000. * (now - estimate.available_s),
                    plan_ms=1000. * wall, plan_overrun=int(info['plan_overrun'] or (
                        timing.mode() != 'fixed' and wall > self.cage_config.period_s)))
        self._ik_timed_out += info['plan_overrun']
        return (None if info['plan_overrun'] else goal), info

    def decision_summary(self):
        return dict(center_observations=self.support.observations, valid_contact_centers=self.support.valid_estimates,
                    ik_requests=self._ik_requests, ik_skipped_without_fresh_center=self._ik_no_estimate,
                    ik_overruns=self._ik_timed_out)


class TactileSphereClosure(TactileSphereMixin, SphereCageClosure):
    """Direct opt-in replacement for the unextended sphere cage hand."""
