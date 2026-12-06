"""Arrival reserve from the observed intercept and robot motion budgets."""

import mujoco
import numpy as np

from experiments.mobile_observed_catch import ObservedBase
from experiments.two_cart_dispatch import path_clearance
from experiments.two_cart_reassign import ReassignDispatcher
from scene_setup.two_cart_scene import CART_CLEARANCE_M


MIN_SWITCH_MARGIN_S = .043
MIN_IDLE_MARGIN_S = .095
MIN_IDLE_OFFER = .26
_U = np.linspace(0., 1., 19)
_DU = _U[:, None] ** np.arange(5) * np.arange(1, 6)
_DDU = _U[:, None] ** np.arange(4) * [2., 6., 12., 20.]
_UPOW = _U[:, None] ** np.arange(1, 6)


def cart_travel_time(q, v, a, target, limits):
    """Test bounded quintics from the moving state to a stopped cart."""
    distance = np.linalg.norm(target - q)
    speed = min(ObservedBase.speed_limit, max(.96 * ObservedBase.speed_limit, np.linalg.norm(v) + .001))
    accel = min(ObservedBase.accel_limit, max(.92 * ObservedBase.accel_limit, np.linalg.norm(a) + .001))
    rest_time = max(1.875 * distance / speed, np.sqrt(5.774 * distance / accel))
    if np.linalg.norm(v) < .012 and np.linalg.norm(a) < .025:
        return float(rest_time)

    # Uniform spacing also covers paths which briefly continue in the old direction.
    stamps = np.arange(.10, 1.521, .026)
    t = stamps[:, None]
    c1, c2 = t * v, .5 * t**2 * a
    delta = target - q
    coefficients = np.stack((c1, c2, 10. * delta - 6. * c1 - 3. * c2,
                             -15. * delta + 8. * c1 + 3. * c2, 6. * delta - 3. * c1 - c2), axis=1)
    velocity = (_DU @ coefficients) / t[:, :, None]
    acceleration = (_DDU @ coefficients[:, 1:]) / t[:, :, None]**2
    position = q + _UPOW @ coefficients
    fits = ((np.max(np.linalg.norm(velocity, axis=2), axis=1) <= speed)
            & (np.max(np.linalg.norm(acceleration, axis=2), axis=1) <= accel)
            & np.all((position >= limits[:, 0]) & (position <= limits[:, 1]), axis=(1, 2)))
    return float(stamps[np.argmax(fits)]) if np.any(fits) else 1.55


def observation_buffer(track, hit, mode):
    """Time reserve for extrapolation noise and first contact before the aim point."""
    frames = list(track.frames)
    times = np.array([t for t, _ in frames])
    residual = np.asarray([position - track.estimate.at(t)[0] for t, position in frames])
    axis = 0 if mode == 'front' else 2
    centered = times - times.mean()
    factor = np.sqrt(1. / len(times) + (hit - times.mean())**2 / max(1.e-8, centered @ centered))
    noise = max(.001, float(np.sqrt(np.mean(residual[:, axis]**2))))
    speed = max(.5, abs(track.estimate.at(hit)[1][axis]))
    return .024 + float(np.clip(1.75 * noise * factor / speed, .006, .056))


def arm_state(data, arm):
    view = arm.view
    proxy = view.sync(data)
    body = proxy.body('hand/palm_lower')
    rotation = body.xmat.reshape(3, 3)
    palm = arm.capture()
    linear = np.empty((3, view.model.nv))
    angular = np.empty_like(linear)
    mujoco.mj_jac(view.model, proxy, linear, angular, palm, body.id)
    dofs = arm.tracker.dofs
    jac = np.vstack((linear[:, dofs], .16 * angular[:, dofs]))
    inverse = np.linalg.solve(jac @ jac.T + .006**2 * np.eye(6), jac).T
    rotation_error = .5 * np.cross(rotation.T, arm.rotation.T).sum(axis=0)
    return palm, inverse, rotation_error, proxy.qvel[dofs].copy()


def arrival_reserve(data, now, arm, job, track, state):
    cart = arm.cart
    delay = ObservedBase.plan_delay
    direction_changes = job.path.before is not None and job.path.curve.x[0] >= now - 1.e-9
    if direction_changes:
        q, v, a = cart.path.reference(now + delay)
    else:
        q, v, a = data.qpos[cart.qadr], data.qvel[cart.dofs], np.zeros(2)
    if job.path.drive_budget_fraction is None:
        travel = cart_travel_time(q, v, a, job.path.goal, cart.limits)
    else:
        # This distinct profile already has a certified stop and a later
        # replanner should compare its actual remaining execution time.
        travel = max(0., job.path.curve.x[-1] - (now + delay))
    palm, inverse, rotation_error, qv = state
    residual = job.offer.point - palm - np.r_[job.path.goal - data.qpos[cart.qadr], 0.]
    angle = np.zeros(3) if job.offer.mode == 'front' else rotation_error
    dq = inverse @ np.r_[residual, .16 * angle]
    alignment = np.sign(dq) * qv
    motion = np.max(np.maximum(0., np.abs(dq) - .09 * np.maximum(0., alignment)
                               + .10 * np.maximum(0., -alignment)))
    arm_time = max(1.42 * motion / .93, np.sqrt(4.3 * motion / 2.8))
    ready = delay + max(travel + .042, arm_time + .045)
    return float(job.offer.hit - now - ready - observation_buffer(track, job.offer.hit, job.offer.mode))


class ArrivalMarginDispatcher(ReassignDispatcher):
    def __init__(self):
        super().__init__()
        self.policy = 'margin'
        self.margin_decisions = []
        self._last_tick = None
        self._reserve_cache = {}
        self._arm_states = {}
        self._recorded = set()

    def reserve(self, data, now, arm, job, flight):
        if self._last_tick != now:
            self._last_tick = now
            self._reserve_cache = {}
            self._arm_states = {}
        key = id(job)
        if key not in self._reserve_cache:
            if arm.index not in self._arm_states:
                self._arm_states[arm.index] = arm_state(data, arm)
            seconds = arrival_reserve(data, now, arm, job, flight.track, self._arm_states[arm.index])
            self._reserve_cache[key] = (job, seconds)
        return self._reserve_cache[key][1]

    def idle_offer_ok(self, data, now, arm, job, flights):
        if job.value > .32:
            return True
        return job.value >= MIN_IDLE_OFFER and self.reserve(data, now, arm, job, flights[job.offer.slot]) >= MIN_IDLE_MARGIN_S

    def check_transition(self, data, now, old_slot, trigger, companion, arms, flights):
        margins = {str(arm.index): None for arm in arms}
        jobs = (trigger,) if companion is None else (trigger, companion)
        for job in jobs:
            arm = arms[job.offer.arm]
            margins[str(arm.index)] = self.reserve(data, now, arm, job, flights[job.offer.slot])
        failed = min(value for value in margins.values() if value is not None) < MIN_SWITCH_MARGIN_S
        if failed:
            key = old_slot, trigger.offer.slot, companion is not None
            if key not in self._recorded:
                self._recorded.add(key)
                self.margin_decisions.append(dict(time_s=now, old_ball_id=old_slot, trigger_ball_id=trigger.offer.slot,
                                                  state='rejected', reason='arrival_margin_low', arrival_margins_s=margins))
        return not failed, margins

    def select(self, data, now, candidates, arms, flights):
        chosen = super().select(data, now, candidates, arms, flights)
        occupied = {arm.index for arm in arms if arm.task is not None}
        if (not chosen and not occupied) or len(chosen) + len(occupied) == len(arms):
            return chosen
        used_arms = {job.offer.arm for job in chosen}
        used_balls = {job.offer.slot for job in chosen}
        paths = [arm.cart.path for arm in arms]
        for job in chosen:
            paths[job.offer.arm] = job.path
        for arm in arms:
            if arm.index in used_arms or arm.task is not None:
                continue
            extra = []
            for slot, jobs in self.last_options.get(arm.index, {}).items():
                if slot in used_balls or now - candidates[slot].first_estimate.time < .04 - 1.e-9:
                    continue
                for job in jobs:
                    if job.value < MIN_IDLE_OFFER:
                        continue
                    reserve = self.reserve(data, now, arm, job, flights[slot])
                    proposed = paths.copy()
                    proposed[arm.index] = job.path
                    if reserve >= MIN_IDLE_MARGIN_S and path_clearance(proposed, now) >= CART_CLEARANCE_M + .025:
                        extra.append((job.value + .35 * reserve, job))
            if extra:
                chosen.append(max(extra, key=lambda item: item[0])[1])
        return chosen
