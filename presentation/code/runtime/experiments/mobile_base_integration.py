"""Opt-in model-based additions for the single-cart catcher."""
import time
import numpy as np

from controllers.base_interface import base_request
from controllers.catching_mpc import CatchingMPC
from controllers.wind_track import WindAwarePlanner
from experiments.mixed_mobile_observed_catch import MixedBase
from experiments.mobile_plan_gated_preshape import PlanGatedMPC


class LoggedBase(MixedBase):
    """Record requests at delivered estimate updates without changing the native goal."""
    def begin(self, data):
        super().begin(data)
        self.request_log = []
        self._last_estimate = None

    def command(self, data, now, estimate):
        self._cart_now = data.qpos[self.qadr].copy()
        added = False
        if estimate is not None and estimate is not self._last_estimate:
            self._last_estimate = estimate
            home = self.standby + np.r_[self._cart_now, 0.]
            request = base_request(estimate, home, radius=.15)
            if request is not None:
                self.request_log.append(dict(time_s=float(now), crossing_s=request.crossing_time,
                    offset=request.offset.tolist(), displacement=request.displacement.tolist(),
                    cart_position=self._cart_now.tolist()))
                added = True
        result = super().command(data, now, estimate)
        if added:
            self.request_log[-1].update(cart_speed_m_s=float(np.linalg.norm(data.qvel[self.dofs])),
                commanded_goal=None if self.goal is None else self.goal.tolist(),
                planned_stop_s=None if self.curve is None else float(self.curve.x[-1]))
        return result


class RequestBase(LoggedBase):
    """Move only the estimated offset outside the empirical arm-only radius."""
    def __init__(self, model, standby):
        super().__init__(model, standby)
        self.settle_lead = .15

    def choose_height(self, data, now, estimate):
        # Match base_request's descending crossing at the fixed home height.
        return self.standby[2]

    def update(self, data, now, estimate, initial):
        crossing = estimate.descending_crossing(float(self.standby[2]))
        if crossing is None or crossing - now <= self.settle_lead:
            return
        # A later revised estimate must not retain a motion curve whose planned
        # completion is already later than the revised required deadline.
        if not initial and self.curve is not None and self.curve.x[-1] > crossing - self.settle_lead + 1.e-9:
            return
        super().update(data, now, estimate, initial)

    def goal_for_contact(self, point, height):
        # point and standby are in world coordinates; the desired displacement
        # is relative to the currently measured cart position.
        home = self.standby[:2] + self._cart_now
        offset = np.asarray(point[:2]) - home
        distance = float(np.linalg.norm(offset))
        move = offset * (max(0., distance - .15) / distance) if distance else np.zeros(2)
        return self._cart_now + move


class GuardedRequestBase(RequestBase):
    """Stop and cancel the intercept if an updated deadline invalidates the base plan.

    Future physical arrival is not guaranteed by the sampled reference check. If no
    reference fits, hold measured position and mark the failure explicitly.
    """
    def begin(self, data):
        super().begin(data)
        self.abort_catch = False
        self.guard_events = []
        self.guard_samples = []
        self._guard_estimate = None

    def command(self, data, now, estimate):
        fresh = estimate is not None and estimate is not self._guard_estimate
        if fresh:
            self._guard_estimate = estimate
        if self.abort_catch:
            result = super().command(data, now, None)
        else:
            result = super().command(data, now, estimate)
            crossing = None if estimate is None else estimate.descending_crossing(float(self.standby[2]))
            if fresh and crossing is not None and self.curve is not None and self.curve.x[-1] > crossing - self.settle_lead + 1.e-9:
                from controllers.cart_deadline_stop import stopping_curve
                deadline = crossing - self.settle_lead
                q=data.qpos[self.qadr].copy();v=data.qvel[self.dofs].copy()
                curve=stopping_curve(q,v,now,deadline,self.bounds,self.speed_limit,self.accel_limit)
                self.abort_catch=True
                if curve is None:
                    self.curve=None;self.hold=q.copy();self.goal=q.copy()
                else:
                    self.curve=curve;self.velocity=curve.derivative();self.acceleration=curve.derivative(2)
                    self.goal=np.asarray(curve(curve.x[-1])).copy()
                self.guard_events.append(dict(time_s=float(now),deadline_s=float(deadline),
                    speed_m_s=float(np.linalg.norm(v)),reference_feasible=int(curve is not None),
                    planned_stop_s=None if curve is None else float(curve.x[-1])))
                result=super().command(data,now,None)
        if fresh:
            crossing=estimate.descending_crossing(float(self.standby[2]))
            if crossing is not None:
                self.guard_samples.append(dict(time_s=float(now),crossing_s=float(crossing),
                    position=data.qpos[self.qadr].tolist(),speed_m_s=float(np.linalg.norm(data.qvel[self.dofs])),
                    aborted=int(self.abort_catch),goal=None if self.goal is None else self.goal.tolist()))
        return result


class LockedBase(LoggedBase):
    """Arm-only comparison: hold the cart at its pose at launch."""
    def update(self, data, now, estimate, initial):
        self.goal = self.hold.copy()
        self.move_s = now if self.move_s is None else self.move_s
        self.intercept_height = self.standby[2]


class WindMobileMPC(WindAwarePlanner, PlanGatedMPC):
    """Use estimated ball acceleration and a bounded, best-effort QP fallback."""
    def solve(self, data, p, v, now, previous, durations=None):
        start = time.perf_counter()
        plan, info = super().solve(data, p, v, now, previous, durations)
        front = getattr(self.base, 'mode', None) == 'front'
        if plan is None and (front or self.base.goal is not None) and durations and getattr(self, 'anchor', None) is None:
            shift = np.zeros(3) if front else np.r_[self.base.goal - data.qpos[self.base.qadr], 0.]
            orientation, approach = self.orientation, self.approach
            if front:
                self.orientation, self.approach = self.front_orientation, self.front_approach
            try:
                plan, fallback_info = CatchingMPC.solve(self, data, p - shift, v, now, previous,
                                                         sorted(durations)[-3:], _relaxed=True)
            finally:
                self.orientation, self.approach = orientation, approach
            if plan is not None:
                plan.forecast_point = getattr(plan, 'forecast_point', plan.point) + shift
                plan.fallback = True
            info = dict(info, fallback=int(plan is not None), fallback_candidates=fallback_info['feasible_candidates'])
        info['wall_s'] = time.perf_counter() - start
        return plan, info
