"""Opt-in receding-horizon cart replanning for the native single-cart catcher; no learning.

The native ``ObservedBase`` plans one rest-to-rest quintic to a stopped goal ending
``settle_lead`` before the predicted crossing, and allows at most one revision, which keeps the
original end time. When later camera estimates move the crossing earlier, the cart still stops at
the old, now late, time.

``ReplanBase`` keeps the native first plan, goal rule and height band. At every *new* camera
estimate until ``commit_s`` before the predicted crossing it re-plans from the current reference
state (position, velocity, acceleration, so the command stays continuous) to a stopped goal at the
*updated* ``crossing - settle_lead``. If the full goal violates the speed/acceleration limits, it
moves the goal toward the natural stopping point of the current motion (bisection; the quintic's
velocity and acceleration are affine in the goal, so the feasible goals along the segment form an
interval). If even the natural stopping point is infeasible it keeps the current plan, i.e. it
never does worse than native and never cancels the catch. All constants are fixed a priori.
"""
import numpy as np
from scipy.interpolate import BPoly

from experiments.mixed_mobile_observed_catch import MixedBase


def quintic(now, end, state, goal):
    position, velocity, acceleration = state
    zero = np.zeros_like(position)
    return BPoly.from_derivatives([now, end], [[position, velocity, acceleration], [goal, zero, zero]])


def within_limits(curve, now, end, speed_limit, accel_limit, samples=41):
    stamps = np.linspace(now, end, samples)
    speed = np.linalg.norm(curve.derivative()(stamps), axis=1)
    accel = np.linalg.norm(curve.derivative(2)(stamps), axis=1)
    return bool(np.max(speed) <= speed_limit + .005 and np.max(accel) <= accel_limit + .01)


def natural_stop(state, duration):
    """Goal that the minimum-jerk rest-to-rest quintic reaches with zero added motion intent."""
    position, velocity, acceleration = state
    return position + .5 * duration * velocity + duration**2 / 12. * acceleration


class ReplanBase(MixedBase):
    commit_s = .25          # no goal or timing change closer than this to the predicted crossing
    min_interval_s = .04    # at most one replan per two 20 ms camera frames

    def begin(self, data):
        super().begin(data)
        self._fresh_estimate = None
        self._last_replan = None
        self.replans = []

    def command(self, data, now, estimate):
        fresh = estimate is not None and estimate is not self._fresh_estimate
        if fresh:
            self._fresh_estimate = estimate
        # Native allows one revision; permit one per fresh estimate instead.
        self.adjusted = not fresh
        super().command(data, now, estimate)

    def update(self, data, now, estimate, initial):
        if initial or self.curve is None:
            return super().update(data, now, estimate, initial)
        if self._last_replan is not None and now - self._last_replan < self.min_interval_s - 1e-9:
            return
        height = self.intercept_height
        hit = estimate.descending_crossing(height)
        if hit is None or hit - now < self.commit_s:
            return
        end = hit - self.settle_lead
        if end - now < .05:
            return
        t = np.clip(now, self.curve.x[0], self.curve.x[-1])
        state = (np.asarray(self.curve(t)), np.asarray(self.velocity(t)), np.asarray(self.acceleration(t)))
        desired = np.clip(self.goal_for_contact(estimate.at(hit)[0], height),
                          self.bounds[:, 0] + .08, self.bounds[:, 1] - .08)
        rest = np.clip(natural_stop(state, end - now), self.bounds[:, 0] + .08, self.bounds[:, 1] - .08)

        def fits(goal):
            curve = quintic(now, end, state, goal)
            return curve if within_limits(curve, now, end, self.speed_limit, self.accel_limit) else None

        chosen, fraction = fits(desired), 1.
        if chosen is None:
            if fits(rest) is None:
                self.replans.append(dict(time_s=float(now), crossing_s=float(hit), outcome='kept'))
                return
            lo, hi = 0., 1.
            for _ in range(12):
                mid = .5 * (lo + hi)
                if fits(rest + mid * (desired - rest)) is not None:
                    lo = mid
                else:
                    hi = mid
            fraction = lo
            chosen = fits(rest + lo * (desired - rest))
        goal = np.asarray(chosen(end))
        self.goal, self.curve = goal, chosen
        self.velocity, self.acceleration = chosen.derivative(), chosen.derivative(2)
        self._last_replan = now
        self.replans.append(dict(time_s=float(now), crossing_s=float(hit), planned_stop_s=float(end),
                                 fraction=float(fraction), outcome='full' if fraction == 1. else 'shrunk'))
