"""Causal assignment of observed flight tracks to arms on one shared carriage."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.interpolate import BPoly

from experiments.integrated_observed_catch import APEX_THRESHOLDS, BANDS
from experiments.mobile_observed_catch import ObservedBase
from scene_setup.mobile_scene import BASE_JOINTS


@dataclass(frozen=True)
class Offer:
    slot: int
    arm: int
    hit: float
    point: np.ndarray
    mode: str
    value: float


@dataclass(frozen=True)
class CartPath:
    goal: np.ndarray
    curve: BPoly | None = None
    velocity: BPoly | None = None
    acceleration: BPoly | None = None
    before: 'CartPath | None' = None
    drive_budget_fraction: float | None = None

    def reference(self, now):
        if self.curve is None:
            return self.goal, np.zeros(2), np.zeros(2)
        if self.before is not None and now < self.curve.x[0]:
            return self.before.reference(now)
        stamp = np.clip(now, self.curve.x[0], self.curve.x[-1])
        return self.curve(stamp), self.velocity(stamp), self.acceleration(stamp)

    def positions(self, stamps):
        if self.curve is None:
            return np.repeat(self.goal[None, :], len(stamps), axis=0)
        points = self.curve(np.clip(stamps, self.curve.x[0], self.curve.x[-1]))
        if self.before is not None:
            early = stamps < self.curve.x[0]
            if np.any(early):
                points[early] = self.before.positions(stamps[early])
        return points


class SharedCart:
    """Keep one committed trajectory while either arm uses the carriage."""

    def __init__(self, model, data, *, joint_names=BASE_JOINTS, body_name='link_base'):
        self.qadr = [model.joint(name).qposadr[0] for name in joint_names]
        self.dofs = [model.joint(name).dofadr[0] for name in joint_names]
        self.ids = [model.actuator(name).id for name in joint_names]
        self.limits = model.actuator_ctrlrange[self.ids]
        self.kp = model.actuator_gainprm[self.ids, 0]
        self.kd = -model.actuator_biasprm[self.ids, 2]
        self.damping = model.dof_damping[self.dofs]
        self.mass = model.body_subtreemass[model.body(body_name).id] + model.dof_armature[self.dofs]
        self.path = CartPath(data.qpos[self.qadr].copy())
        self.refined = False

    def travel_from_rest(self, duration):
        return min(ObservedBase.speed_limit * duration / 1.875,
                   ObservedBase.accel_limit * duration**2 / 5.774)

    def propose(self, data, now, hit, target, *, continuous=False):
        start = now + ObservedBase.plan_delay
        end = hit - (.085 if continuous else .10)
        duration = end - start
        if duration < .22:
            return None
        if continuous:
            q, v, acceleration = self.path.reference(start)
        else:
            q = data.qpos[self.qadr].copy()
            v = data.qvel[self.dofs].copy()
            acceleration = np.zeros(2)
        target = np.clip(target, self.limits[:, 0] + .08, self.limits[:, 1] - .08)
        offset = target - q
        distance = np.linalg.norm(offset)
        if distance < .010:
            return None
        limit = min(ObservedBase.speed_limit * duration / 1.875, ObservedBase.accel_limit * duration**2 / 5.774)
        # Measured velocity can be nonzero when a previous interception timed out.
        fractions = (1., .85, .65, .50, .38) if continuous else (1., .85, .65)
        for fraction in fractions:
            scale = fraction * min(1., limit / distance) if continuous else min(1., fraction * limit / distance)
            goal = q + scale * offset
            zero = np.zeros(2)
            curve = BPoly.from_derivatives([start, end], [[q, v, acceleration], [goal, zero, zero]])
            speed, accel = curve.derivative(), curve.derivative(2)
            stamps = np.linspace(start, end, 25)
            if (np.max(np.linalg.norm(speed(stamps), axis=1)) <= ObservedBase.speed_limit + .005
                    and np.max(np.linalg.norm(accel(stamps), axis=1)) <= ObservedBase.accel_limit + .01):
                if continuous and np.any((curve(stamps) < self.limits[:, 0]) | (curve(stamps) > self.limits[:, 1])):
                    continue
                return CartPath(goal, curve, speed, accel, self.path if continuous else None)
        return None

    def refine(self, now, arms):
        """Apply one small shared correction using later delivered camera frames."""
        path = self.path
        if self.refined or path.curve is None or now < path.curve.x[0] + .14:
            return
        end = path.curve.x[-1]
        tasks = [arm for arm in arms if arm.task is not None]
        if end - now < .20 or not tasks or any(arm.task.row['contact_s'] is not None or arm.base.mode != 'arc' for arm in tasks):
            return
        self.refined = True
        corrections = []
        for arm in tasks:
            estimate = arm.task.track.estimate
            hit = estimate.descending_crossing(arm.base.intercept_height)
            if hit is not None:
                point = estimate.at(hit)[0]
                corrections.append(point[:2] - local_palm_xy(point[2]) - arm.view.offset_xy - path.goal)
        if not corrections:
            return
        delta = np.mean(corrections, axis=0)
        magnitude = np.linalg.norm(delta)
        if magnitude < .003 or magnitude > .12:
            return
        delta *= min(1., .030 / magnitude)
        q, v, a = path.reference(now)
        zero = np.zeros(2)
        for gain in (1., .5):
            goal = path.goal + gain * delta
            curve = BPoly.from_derivatives([now, end], [[q, v, a], [goal, zero, zero]])
            speed, accel = curve.derivative(), curve.derivative(2)
            stamps = np.linspace(now, end, 25)
            if (np.max(np.linalg.norm(speed(stamps), axis=1)) <= ObservedBase.speed_limit + .005
                    and np.max(np.linalg.norm(accel(stamps), axis=1)) <= ObservedBase.accel_limit + .01):
                self.path = CartPath(goal, curve, speed, accel)
                for arm in tasks:
                    arm.base.goal = goal + arm.view.offset_xy
                    arm.task.row['cart_goal'] = goal.tolist()
                return

    def command(self, data, now):
        q, v, a = self.path.reference(now)
        data.ctrl[self.ids] = np.clip(q + (self.mass * a + (self.kd + self.damping) * v) / self.kp,
                                     self.limits[:, 0], self.limits[:, 1])


def arc_offers(estimate, now):
    p, v = estimate.at(now)
    apex = p[2] + max(0., v[2])**2 / (-2. * estimate.gravity[2])
    preferred = int(np.searchsorted(APEX_THRESHOLDS, apex))
    for band, height in enumerate(BANDS):
        hit = estimate.descending_crossing(height)
        if hit is not None and .16 <= hit - now <= 1.15:
            point, incoming = estimate.at(hit)
            if incoming[2] < -.45:
                yield hit, point, .055 * abs(band - preferred)


def local_palm_xy(height):
    return np.array([np.interp(height, BANDS, (.485, .425, .320)), -.015])


def arm_offer(estimate, now, slot, arm, mount, palm, cart_xy, path_goal, arc):
    # Frontal catches use the same near-field test as MixedBase. Translating the
    # chassis while an arm executes a short intercept would invalidate its QP.
    direction = np.array([-1., 0., 0.])
    level = float(direction @ palm)
    if np.linalg.norm(cart_xy - path_goal) <= .035:
        hit = estimate.horizontal_crossing(direction, level)
        if hit is not None and .12 <= hit - now <= .40:
            point, velocity = estimate.at(hit)
            if abs(velocity[2]) <= 1.15 and np.all(np.abs(point[1:] - palm[1:]) < [.10, .14]):
                return Offer(slot, arm, hit, point, 'front', float(np.linalg.norm(point - palm)))
    best = None
    for hit, point, band_penalty in arc:
        prediction = path_goal + mount + local_palm_xy(point[2])
        offset = point[:2] - prediction
        if abs(offset[1]) > .145 or abs(offset[0]) > .16:
            continue
        cost = np.linalg.norm(offset) + band_penalty + .18 * abs(point[2] - palm[2])
        if best is None or cost < best.value:
            best = Offer(slot, arm, hit, point, 'arc', float(cost))
    return best


def dispatch(cart, data, now, tracks, arms):
    """Enumerate small matchings for the currently observed balls and idle arms."""
    idle = [arm for arm in arms if arm.task is None]
    if not tracks or not idle:
        return []
    cart_xy = data.qpos[cart.qadr]
    arc = {slot: tuple(arc_offers(track.estimate, now)) for slot, track in tracks.items()}
    paths = [cart.path]
    palms = {arm.index: arm.capture() for arm in idle}
    if len(idle) == len(arms):
        for options in arc.values():
            for hit, point, _ in options:
                for arm in idle:
                    goal = point[:2] - local_palm_xy(point[2]) - arm.view.offset_xy
                    path = cart.propose(data, now, hit, goal)
                    if path is not None:
                        paths.append(path)

    best = (0, 0.)
    choice = []
    chosen_path = cart.path
    for path in paths:
        by_arm = []
        for arm in idle:
            offers = [arm_offer(track.estimate, now, slot, arm.index, arm.view.offset_xy,
                                palms[arm.index], cart_xy, path.goal, arc[slot]) for slot, track in tracks.items()]
            by_arm.append([None, *(offer for offer in offers if offer is not None)])
        for subset in product(*by_arm):
            selected = [offer for offer in subset if offer is not None]
            if len({offer.slot for offer in selected}) != len(selected):
                continue
            if path is not cart.path and any(offer.mode == 'front' for offer in selected):
                continue
            if path.curve is not None and any(offer.hit < path.curve.x[-1] + .06 for offer in selected):
                continue
            # Lower cost and earlier interception break ties at fixed cardinality.
            cost = sum(offer.value + .025 * (offer.hit - now) for offer in selected)
            cost += .09 * np.linalg.norm(path.goal - cart_xy)
            score = (len(selected), -float(cost))
            if score > best:
                best, choice, chosen_path = score, selected, path
    if chosen_path is not cart.path:
        cart.path = chosen_path
        cart.refined = False
    return choice
