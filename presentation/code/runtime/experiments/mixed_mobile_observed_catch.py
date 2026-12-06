"""Mixed-height mobile catches and short frontal flights on one causal cadence."""
import argparse
from functools import partial
import json

import numpy as np

from controllers.catch_approach import CatchApproach
from controllers.catching_mpc import CatchingMPC
from experiments.continuous_front_catch import CadenceViolation, home_data, lane_rotation, run_observed_sequence
from experiments.integrated_observed_catch import HeightAwareBase, IntegratedCatchMPC, OFFSETS, PERIOD, READY_POSTURE
from experiments.integrated_observed_catch import SHOTS as ARC_SHOTS
from experiments.learned_velocity_match import ROOT
from experiments.observed_long_arc import capture_center
from experiments.wide_observed_catch import launch_conditions, lower_palm_for_release
from scene_setup.mobile_scene import build_mobile_scene


# These values configure the simulator's launcher, never the interception policy.
# Short specifications contain heading, flight time, horizontal & vertical speeds at
# the nominal point, and its world xyz. Arc specifications use the integrated format.
SHOTS = (
    *(("arc", shot) for shot in ARC_SHOTS[:-1]),
    ("short", (2., .300, 1.24, -.10, (.552, .409, .758))),
    ("short", (-5., .282, 1.24, .46, (.552, .409, .763))),
    ("short", (0., .268, 1.24, .85, (.562, .419, .799))),
    ("arc", (-170., .50, .43, .936, (-.080, .31, .070))),
)


class MixedBase(HeightAwareBase):
    """Keep the cart parked for nearby short flights selected from camera data."""

    def begin(self, data):
        super().begin(data)
        self.mode = None
        self.short_plane = None
        self.observed_horizontal_speed = None
        self.retention_preshape_angle = None

    def command(self, data, now, estimate):
        if estimate is not None and self.mode is None:
            self.observed_horizontal_speed = float(np.linalg.norm(estimate.velocity[:2]))
            palm = capture_center(data)
            direction = np.array([-1., 0., 0.])
            level = float(direction @ palm)
            arrival = estimate.horizontal_crossing(direction, level)
            self.mode = "arc"
            if arrival is not None and .12 <= arrival - now <= .40:
                point, velocity = estimate.at(arrival)
                if abs(velocity[2]) <= 1.15 and np.all(np.abs(point[1:] - palm[1:]) < [.10, .14]):
                    self.short_plane = direction, level
                    self.mode = "front"
        super().command(data, now, None if self.mode == "front" else estimate)

    def short_crossings(self, estimate):
        if self.short_plane is None:
            return None
        direction, level = self.short_plane
        return [stamp for offset in (-.042, -.028, -.014, 0., .014, .028, .042)
                if (stamp := estimate.horizontal_crossing(direction, level + offset)) is not None]

    def commanded_acceleration(self, now):
        if self.curve is None:
            return np.zeros(2)
        return self.acceleration(np.clip(now, self.curve.x[0], self.curve.x[-1]))


class MixedCatchMPC(IntegratedCatchMPC):
    def __init__(self, model, data, *args, **kwargs):
        super().__init__(model, data, *args, **kwargs)
        self.front_orientation = data.body(self.checker.palm).xmat.reshape(3, 3).copy()
        self.front_approach = CatchApproach(fraction=.30)

    def solve(self, data, p, v, now, previous, durations=None):
        if self.base.mode != "front":
            return super().solve(data, p, v, now, previous, durations)
        orientation, approach = self.orientation, self.approach
        self.orientation, self.approach = self.front_orientation, self.front_approach
        try:
            return CatchingMPC.solve(self, data, p, v, now, previous, durations=durations)
        finally:
            self.orientation, self.approach = orientation, approach


def short_launch(model, shot):
    heading, duration, speed, vertical, xyz = shot
    point = np.asarray(xyz)
    incoming = lane_rotation(heading) @ [-speed, 0., vertical]
    gravity = model.opt.gravity
    start = point - duration * incoming + .5 * gravity * duration * (duration - model.opt.timestep)
    if start[2] <= model.geom("projectile").size[0] + .015:
        raise ValueError("Short launch starts too close to the floor")
    return heading, start, incoming - duration * gravity, point, incoming


def prepare_sequence(*, improved_tracking=False):
    model = build_mobile_scene(previous_ball=True)
    data = home_data(model, READY_POSTURE)
    center = capture_center(data).copy()
    rotation = data.body("hand/palm_lower").xmat.reshape(3, 3).copy()
    base = MixedBase(model, center)
    base.arm_feedforward = improved_tracking
    base.checked_handover = improved_tracking
    trial_options = dict(heights=OFFSETS, intercept_origin=center, approach=CatchApproach(fraction=.14),
                         release_motion=lower_palm_for_release, release_dwell=.772, base_controller=base)
    planner = partial(MixedCatchMPC, base=base, capture_rotation=rotation)
    return model, data, trial_options, planner


def run_sequence(shots=SHOTS, *, output_name=None, seed=3401, improved_tracking=False):
    model, data, trial_options, planner = prepare_sequence(improved_tracking=improved_tracking)
    center = trial_options["intercept_origin"]
    launches = [short_launch(model, shot) if kind == "short" else launch_conditions(model, center, shot)
                for kind, shot in shots]
    return run_observed_sequence(model, data, launches, trial_options=trial_options,
        release_after=1.88, output_name=output_name, planner_type=planner, seed=seed, period=PERIOD,
        carry_previous_ball=True)


def perturb_shots(seed):
    rng = np.random.default_rng(seed)
    shots = []
    for kind, shot in SHOTS:
        if kind == "short":
            parameters = np.array(shot[:4]) + rng.uniform(-1., 1., 4) * [2., .004, .025, .04]
            time_index, spread = 1, [.007, .006, .007]
        else:
            parameters = np.array(shot[:4]) + rng.uniform(-1., 1., 4) * [4., .020, .018, .008]
            time_index, spread = 3, [.012, .012, .012]
        parameters[time_index] = np.rint(parameters[time_index] / .002) * .002
        point = np.asarray(shot[-1]) + rng.uniform(-1., 1., 3) * spread
        shots.append((kind, (*parameters.tolist(), point.tolist())))
    return shots


def validate_sequences():
    """Pair the baseline and tracking interventions on unseen continuous sequences."""
    cases = []
    for seed in range(3821, 3824):
        shots = perturb_shots(seed)
        for improved in (False, True) if seed % 2 else (True, False):
            failure = None
            try:
                rows = run_sequence(shots, seed=seed, improved_tracking=improved)["results"]
            except CadenceViolation as error:
                rows, failure = error.completed, str(error)
            cases.append(dict(seed=seed, improved_tracking=improved, scheduled=len(shots),
                              failure=failure, launcher=shots, results=rows))
    totals = {}
    for name, improved in (("baseline", False), ("intervention", True)):
        sequences = [case for case in cases if case["improved_tracking"] == improved]
        rows = [row for case in sequences for row in case["results"]]
        matched = [(kind, row) for case in sequences for (kind, _), row in zip(case["launcher"], case["results"])]
        totals[name] = dict(
            scheduled=sum(case["scheduled"] for case in sequences), launched=len(rows),
            held=sum(row["held"] for row in rows), qualified=sum(row["qualified"] for row in rows),
            arm_deadline_misses=sum(row["arm_deadline_misses"] for row in rows),
            first_contact_deadline_misses=sum(bool(row["missed_first_contact_command"]) for row in rows),
            observed_incoming={kind: dict(
                contacts=sum(row["incoming_direction"] == kind for _, row in matched),
                qualified=sum(row["qualified"] for _, row in matched if row["incoming_direction"] == kind))
                for kind in ("horizontal", "rising", "descending")})
    (ROOT / "mixed_mobile_validation.json").write_text(
        json.dumps(dict(period_s=PERIOD, totals=totals, sequences=cases), indent=2) + "\n", encoding="utf-8")
    print(json.dumps(totals), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="paired fresh-trajectory tracking comparison")
    if parser.parse_args().validate:
        validate_sequences()
    else:
        run_sequence(output_name="mixed_mobile_observed_catch")
