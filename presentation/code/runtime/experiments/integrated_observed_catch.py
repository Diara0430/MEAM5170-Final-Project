"""Short-cadence observed interception at separated locations and heights."""
import argparse
from functools import partial
import json
import time

import mujoco
import numpy as np

from controllers.catch_approach import CatchApproach
from controllers import timing
from controllers.catching_mpc import AccelerationReference
from experiments.continuous_front_catch import CadenceViolation, home_data, run_observed_sequence
from experiments.run_paths import ROOT
from experiments.mobile_observed_catch import MobileCatchMPC, ObservedBase
from experiments.observed_long_arc import capture_center
from experiments.wide_observed_catch import READY_POSTURE, launch_conditions, lower_palm_for_release
from scene_setup.mobile_scene import build_mobile_scene


PERIOD = 2.50
BANDS = (.760, .880, 1.020)
APEX_THRESHOLDS = (1.48, 1.73)
OFFSETS = (-.028, -.014, 0., .014, .028)

# Launcher specifications only. The base predicts the height and location from camera data.
SHOTS = (
    (-30., .71, .46, .920, (.14, -.21, .080)),
    (-80., .68, .49, .972, (.43, -.55, .105)),
    (5., .82, .12, .980, (.67, -.04, -.025)),
    (4., .65, .12, .978, (.52, .45, -.020)),
    (-55., .58, .12, .792, (.26, .64, -.130)),
    (-40., .61, .12, .786, (.03, .42, -.150)),
    (-176.4872, .60974, .29309, .894, (-.09559, .08653, -.03276)),
)


class HeightAwareBase(ObservedBase):
    """Use the observed apex to choose a height band, with a travel check."""

    def __init__(self, model, standby, *, thresholds=APEX_THRESHOLDS, settle_lead=.09):
        super().__init__(model, standby)
        self.thresholds = thresholds
        self.settle_lead = settle_lead

    def choose_height(self, data, now, estimate):
        position, velocity = estimate.at(now)
        remaining_rise = max(0., velocity[2])
        apex = position[2] + remaining_rise**2 / (-2. * estimate.gravity[2])
        level = np.searchsorted(self.thresholds, apex)
        base_position = data.qpos[self.qadr]
        for height in reversed(BANDS[:level + 1]):
            hit = estimate.descending_crossing(height)
            if hit is None or hit - now < .36:
                continue
            goal = self.goal_for_contact(estimate.at(hit)[0], height)
            available = hit - now - self.settle_lead
            travel = min(self.speed_limit * available / 1.875, self.accel_limit * available**2 / 5.774)
            if np.linalg.norm(goal - base_position) <= travel + .075:
                return height
        return BANDS[0]

    def goal_for_contact(self, point, height):
        # At higher contacts the arm needs to fold toward the base to keep the
        # same palm angle. The offsets are from local inverse-kinematics probes.
        local_x = np.interp(height, BANDS, (.485, .425, .320))
        return point[:2] - [local_x, self.standby[1]]


class IntegratedCatchMPC(MobileCatchMPC):
    """Use inverse kinematics to approach a large displacement before the local QP can reach it."""

    def solve(self, data, p, v, now, previous, durations=None):
        start = time.perf_counter()
        plan, info = super().solve(data, p, v, now, previous, durations)
        if plan is not None or self.base.goal is None or not durations or (timing.mode() != 'fixed' and info["wall_s"] > .014):
            return plan, info

        hit = self.observer.estimate.descending_crossing(self.base.intercept_height)
        if hit is None or hit - now < .33:
            return None, info
        point = self.observer.estimate.at(hit)[0]
        goal_shift = np.r_[self.base.goal - data.qpos[self.base.qadr], 0.]
        checker = self.checker
        checker.state = data
        q_goal, _, _ = checker.solve_pose(point - goal_shift, self.orientation)
        if q_goal is not None:
            plan = self.approach_reference(data, now, hit, point, q_goal, previous)
        info["wall_s"] = time.perf_counter() - start
        return plan, info

    def approach_reference(self, data, now, hit, point, q_goal, previous):
        checker = self.checker
        _, _, old_acceleration = previous.reference(now)
        speed = data.qvel[checker.dofs]
        q = data.qpos[checker.qadr] + self.period * (speed + .5 * self.period * old_acceleration)
        v = speed + self.period * old_acceleration
        duration = min(.60, hit - now - .05)
        half = duration / 2
        stopped = q + half * v
        inertia = np.empty((self.model.nv, self.model.nv))
        mujoco.mj_fullM(self.model, data, inertia)
        mass = inertia[np.ix_(checker.dofs, checker.dofs)]
        bias = data.qfrc_bias[checker.dofs] - data.qfrc_passive[checker.dofs]
        start = now + self.period
        for fraction in (1., .65, .4):
            displacement = fraction * (q_goal - stopped)
            first = (displacement - .5 * half * v) / half**2
            second = -v / half - first
            torque = mass @ np.column_stack((first, second)) + bias[:, None]
            if (np.max(np.abs([first, second])) > self.acceleration_limit
                    or np.any(torque < self.force_limits[:, :1]) or np.any(torque > self.force_limits[:, 1:])):
                continue
            plan = AccelerationReference(start, start + duration, point, self.orientation,
                                         q, v, first, second)
            probe = mujoco.MjData(self.model)
            probe.qpos[:] = data.qpos
            for stamp in np.linspace(start, start + duration, 5):
                position, velocity, _ = plan.reference(stamp)
                if (np.any(position < checker.lower) or np.any(position > checker.upper)
                        or np.max(np.abs(velocity)) > self.planning_speed_limit):
                    break
                probe.qpos[checker.qadr] = position
                mujoco.mj_forward(self.model, probe)
                if any(contact.dist < -.001 and self.model.body("projectile").id not in
                       self.model.geom_bodyid[[contact.geom1, contact.geom2]] for contact in probe.contact):
                    break
            else:
                return plan
        return None


def run_sequence(shots=SHOTS, *, output_name=None, seed=3401, thresholds=APEX_THRESHOLDS,
                 settle_lead=.09, release_motion_delay=.16):
    model = build_mobile_scene(previous_ball=True)
    data = home_data(model, READY_POSTURE)
    center = capture_center(data).copy()
    rotation = data.body("hand/palm_lower").xmat.reshape(3, 3).copy()
    base = HeightAwareBase(model, center, thresholds=thresholds, settle_lead=settle_lead)
    launches = [launch_conditions(model, center, shot) for shot in shots]
    return run_observed_sequence(model, data, launches,
        trial_options=dict(heights=OFFSETS, intercept_origin=center, approach=CatchApproach(fraction=.14),
                           release_motion=lower_palm_for_release, release_dwell=.772, release_motion_delay=release_motion_delay,
                           base_controller=base),
        release_after=1.88, output_name=output_name,
        planner_type=partial(IntegratedCatchMPC, base=base, capture_rotation=rotation),
        seed=seed, period=PERIOD, carry_previous_ball=True)


def validate_sequences():
    """Pair release timings on fresh launcher geometry and camera noise."""
    delays = {"video": .16, "early": .04}
    sequences = []
    for seed in range(3471, 3474):
        rng = np.random.default_rng(seed)
        shots = []
        for heading, distance, launch_z, flight, xyz in SHOTS:
            launch = np.array([heading, distance, launch_z, flight]) + rng.uniform(
                [-5., -.030, -.024, -.008], [5., .030, .024, .008])
            launch[3] = np.rint(launch[3] / .002) * .002
            shots.append([*launch.tolist(), (xyz + rng.uniform(-.018, .018, size=3)).tolist()])
        order = tuple(delays) if seed % 2 else tuple(reversed(delays))
        for mode in order:
            failure = None
            try:
                rows = run_sequence(shots, seed=seed, release_motion_delay=delays[mode])["results"]
            except CadenceViolation as error:
                rows, failure = error.completed, str(error)
            sequences.append(dict(seed=seed, mode=mode, launcher_parameters=shots, shots=len(SHOTS),
                                  held=sum(row["held"] for row in rows), qualified=sum(row["qualified"] for row in rows),
                                  results=rows, cadence_violation=failure))
    totals = {}
    for mode in delays:
        rows = [seq for seq in sequences if seq["mode"] == mode]
        totals[mode] = {key: sum(sequence[key] for sequence in rows) for key in ("shots", "held", "qualified")}
        totals[mode]["not_launched"] = totals[mode]["shots"] - sum(len(sequence["results"]) for sequence in rows)
    (ROOT / "integrated_observed_validation.json").write_text(
        json.dumps(dict(period_s=PERIOD, release_motion_delays_s=delays, totals=totals, sequences=sequences),
                   indent=2) + "\n", encoding="utf-8")
    print(json.dumps(totals), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="compare release timings on 21 new throws per timing")
    if parser.parse_args().validate:
        validate_sequences()
    else:
        run_sequence(output_name="integrated_observed_catch")
