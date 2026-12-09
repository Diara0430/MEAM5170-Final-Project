"""Continuous ball interception from multiple azimuths and launch heights."""
import argparse
from functools import partial
import time

import numpy as np
from scipy.interpolate import BPoly

from controllers.catch_approach import CatchApproach
from controllers.catching_mpc import CatchingMPC
from controllers.follow_through import StopReference
from controllers.lock_timing import TimingMPC
from experiments.continuous_front_catch import home_data, run_observed_sequence
from experiments.observed_long_arc import capture_center
from scene_setup.scene import build_scene


# Launcher specifications: azimuth, horizontal distance, launch height, flight time,
# and the xyz offset of a point on the flight path. Controller setup is independent.
SHOTS = (
    (0., .74, .13, .70, (.040, -.045, -.025)),
    (-70., .77, .14, .76, (.025, -.140, .025)),
    (100., .78, .12, .82, (-.060, -.010, -.010)),
    (-24., .36, 1.19, .57, (.020, -.055, -.065)),
    (170., .82, .15, .90, (-.085, .045, .020)),
    (-110., .82, .15, .83, (-.055, .095, .080)),
    (49., .65, .72, .89, (-.050, .143, .125)),
    (86., .70, .12, .76, (-.030, .128, .075)),
)
HEIGHT_OFFSETS = (-.09, -.055, -.025, 0., .035, .065, .10)
READY_POSTURE = (0., .4, 0., 2., 0., -1.29, 0.)


class WideCatchMPC(TimingMPC):
    """Move toward an observed interception before retrying its full terminal QP."""

    def __init__(self, *args, capture_rotation, **kwargs):
        super().__init__(*args, **kwargs)
        self.orientation = capture_rotation

    def solve(self, data, p, v, now, previous, durations=None):
        start = time.perf_counter()
        intercept, info = super().solve(data, p, v, now, previous, durations)
        if intercept is not None or not durations:
            return intercept, info

        capture = capture_center(data)
        gravity = getattr(self, 'ball_acceleration', None)
        if gravity is None:
            gravity = self.model.opt.gravity
        candidates = []
        for duration in durations:
            if duration < .34:
                continue
            flight_time = self.period + duration
            point = p + flight_time * (v + .5 * flight_time * gravity)
            incoming = v + flight_time * gravity
            offset = point - capture
            distance = np.linalg.norm(offset)
            if .035 < distance < .28 and incoming @ self.orientation[:, 2] > .2:
                candidates.append((distance, duration, point, incoming, offset))
        if not candidates:
            return None, info

        distance, duration, point, incoming, offset = min(candidates, key=lambda candidate: candidate[0])
        for reach in (.040, .025):
            waypoint = capture + min(.60, reach / distance) * offset
            step_time = min(.37, .58 * duration)
            approach, approach_info = CatchingMPC.solve(
                self, data, p, v, now, previous, durations=[step_time], fixed_target=(waypoint, .20 * incoming))
            if approach is not None:
                approach.forecast_point = point.copy()
                approach_info["wall_s"] = time.perf_counter() - start
                return approach, approach_info
        info["wall_s"] = time.perf_counter() - start
        return None, info


def launch_conditions(model, center, shot):
    heading, distance, height, duration, offset = shot
    target = center + offset
    angle = np.deg2rad(heading)
    position = np.array([target[0] + distance * np.cos(angle),
                         target[1] + distance * np.sin(angle), height])
    gravity = model.opt.gravity
    # Exact discrete free flight on the simulator's 2 ms integration grid.
    velocity = (target - position) / duration - .5 * gravity * (duration + model.opt.timestep)
    return heading, position, velocity, target, velocity + gravity * duration


def lower_palm_for_release(model, data, now):
    """Tip the wrist toward the open fingertips after a ball remains in contact."""
    joints = [data.joint(f"joint{i}") for i in range(1, 8)]
    position = np.array([joint.qpos[0] for joint in joints])
    velocity = np.array([joint.qvel[0] for joint in joints])
    end = position.copy()
    end[5] = min(position[5] + .24, model.joint("joint6").range[1] - .01)
    duration = .66
    zero = np.zeros(7)
    curve = BPoly.from_derivatives([0., duration], [[position, velocity, zero], [end, zero, zero]])
    return StopReference(now, duration, curve, curve.derivative(), curve.derivative(2))


def run_sequence(shots=SHOTS, *, output_name=None):
    model = build_scene("ball")
    data = home_data(model, READY_POSTURE)
    center = capture_center(data).copy()
    rotation = data.body("hand/palm_lower").xmat.reshape(3, 3).copy()
    launches = [launch_conditions(model, center, shot) for shot in shots]
    # The MPC considers multiple heights on the observed 3D trajectory, independent
    # of the launch direction and without a fixed x or y interception point.
    return run_observed_sequence(model, data, launches,
        trial_options=dict(heights=HEIGHT_OFFSETS, intercept_origin=center, approach=CatchApproach(fraction=.14),
                           release_motion=lower_palm_for_release),
        release_after=1.78, output_name=output_name, planner_type=partial(WideCatchMPC, capture_rotation=rotation))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    run_sequence(output_name="wide_observed_catch")
