"""Catch at separated world positions with a vision-guided moving base and arm MPC."""
import argparse
from functools import partial
import time

import numpy as np
from scipy.interpolate import BPoly

from controllers.catch_approach import CatchApproach
from experiments.continuous_front_catch import home_data, run_observed_sequence
from experiments.observed_long_arc import capture_center
from experiments.wide_observed_catch import HEIGHT_OFFSETS, READY_POSTURE, WideCatchMPC, launch_conditions, lower_palm_for_release
from scene_setup.mobile_scene import BASE_JOINTS, build_mobile_scene


SHOTS = (
    (-30., .71, .10, .94, (.22, -.39, -.010)),
    (-80., .75, .19, .94, (.52, -.58, .040)),
    (5., .88, .15, 1.05, (.67, -.05, -.040)),
    (0., .70, .10, .97, (.55, .50, .060)),
    (-55., .57, .11, .86, (.24, .69, .020)),
    (165., .72, .12, 1.03, (-.12, .24, -.040)),
)


class ObservedBase:
    """Translate the palm's work area to the observed trajectory, then settle."""

    speed_limit = 1.65
    accel_limit = 6.2
    plan_delay = .020
    settle_lead = .10

    def __init__(self, model, standby):
        joints = [model.joint(name) for name in BASE_JOINTS]
        self.qadr = [joint.qposadr[0] for joint in joints]
        self.dofs = [joint.dofadr[0] for joint in joints]
        self.ids = [model.actuator(name).id for name in BASE_JOINTS]
        self.kp = model.actuator_gainprm[self.ids, 0]
        self.kd = -model.actuator_biasprm[self.ids, 2]
        self.bounds = model.actuator_ctrlrange[self.ids]
        self.mass = model.body_subtreemass[model.body("link_base").id] + model.dof_armature[self.dofs]
        self.damping = model.dof_damping[self.dofs]
        self.standby = standby.copy()

    def begin(self, data):
        self.hold = data.qpos[self.qadr].copy()
        self.goal = self.move_s = self.estimate_s = self.curve = None
        self.intercept_height = self.standby[2]
        self.adjusted = False

    def command(self, data, now, estimate):
        if estimate is not None:
            if self.estimate_s is None:
                self.estimate_s = estimate.time
            initial = self.goal is None and now >= self.estimate_s + self.plan_delay - 1.e-9
            update = self.goal is not None and not self.adjusted and now >= self.move_s + .10 - 1.e-9
            if initial or update:
                self.update(data, now, estimate, initial)
                self.adjusted |= update

        if self.curve is None:
            data.ctrl[self.ids] = self.hold
            return
        t = np.clip(now, self.curve.x[0], self.curve.x[-1])
        q, v, a = self.curve(t), self.velocity(t), self.acceleration(t)
        feedforward = self.mass * a + (self.kd + self.damping) * v
        target = q + feedforward / self.kp
        data.ctrl[self.ids] = np.clip(target, self.bounds[:, 0], self.bounds[:, 1])

    def update(self, data, now, estimate, initial):
        height = self.choose_height(data, now, estimate) if initial else self.intercept_height
        hit = estimate.descending_crossing(height)
        if hit is None or hit - now < .36:
            return
        goal = self.goal_for_contact(estimate.at(hit)[0], height)
        goal = np.clip(goal, self.bounds[:, 0] + .08, self.bounds[:, 1] - .08)
        end = hit - self.settle_lead if initial else self.curve.x[-1]
        zero = np.zeros(2)
        if initial:
            position, velocity, acceleration = data.qpos[self.qadr], data.qvel[self.dofs], zero
            duration = end - now
            offset = goal - position
            limit = min(self.speed_limit * duration / 1.875, self.accel_limit * duration**2 / 5.774)
            goal = position + min(1., limit / max(1.e-8, np.linalg.norm(offset))) * offset
        else:
            position, velocity, acceleration = self.curve(now), self.velocity(now), self.acceleration(now)
        curve = BPoly.from_derivatives([now, end], [[position, velocity, acceleration], [goal, zero, zero]])
        speed, acceleration_curve = curve.derivative(), curve.derivative(2)
        stamps = np.linspace(now, end, 41)
        if (np.max(np.linalg.norm(speed(stamps), axis=1)) > self.speed_limit + .005
                or np.max(np.linalg.norm(acceleration_curve(stamps), axis=1)) > self.accel_limit + .01):
            return
        self.goal, self.curve = goal, curve
        self.intercept_height = height
        self.velocity, self.acceleration = speed, acceleration_curve
        if initial:
            self.move_s = now

    def choose_height(self, data, now, estimate):
        return self.standby[2]

    def goal_for_contact(self, point, height):
        return point[:2] - self.standby[:2]


class MobileCatchMPC(WideCatchMPC):
    """Reuse the arm QP in the frame of the planned stopped base."""

    def __init__(self, *args, base, **kwargs):
        self.base = base
        super().__init__(*args, workspace_body="link_base", **kwargs)

    def solve(self, data, p, v, now, previous, durations=None):
        start = time.perf_counter()
        if self.base.goal is None:
            return None, dict(wall_s=time.perf_counter() - start, feasible_candidates=0)
        goal_shift = np.r_[self.base.goal - data.qpos[self.base.qadr], 0.]
        plan, info = super().solve(data, p - goal_shift, v, now, previous, durations=durations)
        if plan is not None:
            plan.forecast_point = getattr(plan, "forecast_point", plan.point) + goal_shift
        info["wall_s"] = time.perf_counter() - start
        return plan, info


def run_sequence(shots=SHOTS, *, output_name=None):
    model = build_mobile_scene()
    data = home_data(model, READY_POSTURE)
    center = capture_center(data).copy()
    rotation = data.body("hand/palm_lower").xmat.reshape(3, 3).copy()
    base = ObservedBase(model, center)
    launches = [launch_conditions(model, center, shot) for shot in shots]
    return run_observed_sequence(model, data, launches,
        trial_options=dict(heights=HEIGHT_OFFSETS, intercept_origin=center, approach=CatchApproach(fraction=.14),
                           release_motion=lower_palm_for_release, base_controller=base),
        release_after=1.88, output_name=output_name,
        planner_type=partial(MobileCatchMPC, base=base, capture_rotation=rotation))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    run_sequence(output_name="mobile_observed_catch")
