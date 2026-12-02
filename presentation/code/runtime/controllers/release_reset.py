"""Bounded arm and wrist recovery after the hand releases a ball."""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial import Polynomial
from scipy.interpolate import BPoly, PPoly

from controllers.follow_through import StopReference
from controllers.intercept_planner import extrema


class _ReleaseRecovery:
    def __init__(self, model):
        self.qadr = [model.joint(f"joint{i}").qposadr[0] for i in range(1, 8)]
        self.begin()

    def begin(self):
        self.clear_since = None
        self.next_check = -np.inf
        self.plan = None
        self.readings = {}

    def available_duration(self, now, release_at, sequence_end, touching):
        if touching:
            self.clear_since = None
            return None
        if self.clear_since is None:
            self.clear_since = now
        if now < max(release_at + .28, self.clear_since + .040, self.next_check) - 1.e-9:
            return None
        duration = min(.95, sequence_end - .080 - now)
        if duration < .40:
            return None
        self.next_check = now + .040
        return duration

    def accept(self, plan, now, duration, error, fraction):
        self.plan = plan
        self.readings.update(reset_start_s=now, reset_end_s=now + duration,
                             reset_start_error_rad=error, reset_goal_fraction=fraction)
        return plan

    def sample(self, data):
        if self.plan is None:
            return
        error = self.error(data.qpos[self.qadr])
        if data.time >= self.readings["reset_end_s"] - 1.e-9:
            self.readings.setdefault("reset_end_error_rad", error)
        self.readings["reset_next_error_rad"] = error


class ReleaseReset(_ReleaseRecovery):
    """Return in the cart frame using only the outgoing shot's tactile state."""

    def __init__(self, model, ready_q):
        self.ready_q = np.array(ready_q, dtype=float, copy=True)
        if self.ready_q.shape != (7,) or not np.isfinite(self.ready_q).all():
            raise ValueError("The ready posture must contain seven finite joint angles")
        super().__init__(model)

    def error(self, position):
        return float(np.max(np.abs(position - self.ready_q)))

    def update(self, data, checker, now, release_at, sequence_end, touching, *, tip_reference=None):
        if self.plan is not None:
            return self.plan
        duration = self.available_duration(now, release_at, sequence_end, touching)
        if duration is None:
            return None

        checker.state = data
        position = data.qpos[checker.qadr]
        velocity = data.qvel[checker.dofs]
        acceleration = data.qacc[checker.dofs]
        change = self.ready_q - position
        if np.max(np.abs(change)) < .008 and np.max(np.abs(velocity)) < .02:
            return None
        for fraction in (1., .75, .5, .25):
            goal = position + fraction * change
            coefficients, peak_v, peak_a, margin = checker.trajectory(goal, duration)
            if peak_v <= .90 and peak_a <= 2.8 and margin >= 0. and not checker.path_collision(coefficients):
                zero = np.zeros(7)
                curve = BPoly.from_derivatives([0., duration], [[position, velocity, acceleration], [goal, zero, zero]])
                plan = StopReference(now, duration, curve, curve.derivative(), curve.derivative(2))
                return self.accept(plan, now, duration, self.error(position), fraction)
        return None


@dataclass(frozen=True)
class _WristReturn:
    tip: StopReference
    wrist: StopReference

    def reference(self, t):
        arm = self.tip.reference(t)
        for values, wrist_value in zip(arm, self.wrist.reference(t)):
            values[5] = wrist_value
        return arm


class WristReleaseReset(_ReleaseRecovery):
    """Undo the release tip, preserving the other six release references."""

    def error(self, position):
        return float(abs(position[5] - self.ready_angle))

    def update(self, data, checker, now, release_at, sequence_end, touching, *, tip_reference=None):
        if self.plan is not None:
            return self.plan
        duration = self.available_duration(now, release_at, sequence_end, touching)
        if duration is None or tip_reference is None:
            return None

        checker.state = data
        self.ready_angle = float(tip_reference.reference(tip_reference.start)[0][5])
        position = data.qpos[checker.qadr[5]]
        velocity = data.qvel[checker.dofs[5]]
        acceleration = data.qacc[checker.dofs[5]]
        change = self.ready_angle - position
        if abs(change) < .008 and abs(velocity) < .02:
            return None
        for fraction in (1., .75, .5, .25):
            goal = position + fraction * change
            curve = BPoly.from_derivatives([0., duration], [[position, velocity, acceleration], [goal, 0., 0.]])
            # Normalize time to [0, 1] so the stationary-point checks use the same
            # range as the interception planner.
            coefficients = PPoly.from_bernstein_basis(curve).c[::-1, 0]
            poly = Polynomial(coefficients * duration ** np.arange(len(coefficients)))
            low, high = extrema(poly)
            peak_v = max(map(abs, extrema(poly.deriv()))) / duration
            peak_a = max(map(abs, extrema(poly.deriv(2)))) / duration**2
            if low < checker.lower[5] or high > checker.upper[5] or peak_v > .90 or peak_a > 2.8:
                continue
            wrist = StopReference(now, duration, curve, curve.derivative(), curve.derivative(2))
            plan = _WristReturn(tip_reference, wrist)
            positions = (plan.reference(t)[0] for t in np.linspace(now, now + duration, 41))
            if not checker.sampled_path_collision(positions):
                self.readings.update(reset_reference_peak_speed_rad_s=peak_v,
                                     reset_reference_peak_accel_rad_s2=peak_a)
                return self.accept(plan, now, duration, float(abs(change)), fraction)
        return None
