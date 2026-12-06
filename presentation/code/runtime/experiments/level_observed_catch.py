"""Continuous front catches with near-level and rising incoming balls."""
import argparse
import json

import numpy as np

from experiments.continuous_front_catch import home_data, lane_rotation, run_observed_sequence
from experiments.front_catch import FRONT, PLANES_M, POSTURES
from experiments.learned_velocity_match import ROOT
from experiments.observed_long_arc import capture_center
from scene_setup.scene import build_scene


# Launcher parameters only: azimuth, nominal flight time, horizontal speed,
# vertical speed at nominal crossing, and lateral and vertical offsets.
SHOTS = (
    (10., .294, 1.24, .34, -.007, .005),
    (-10., .268, 1.24, .75, .000, -.015),
    (0., .298, 1.24, .25, .015, -.008),
    (10., .268, 1.24, .92, .000, .015),
    (-7., .275, 1.12, .50, -.005, .073),
    (-5., .270, 1.20, .80, .020, .075),
)


class UnsafeFrontLaunch(ValueError):
    def __init__(self, height_m, minimum_m):
        self.height_m = float(height_m)
        self.minimum_m = float(minimum_m)
        super().__init__("A front shot would start too close to the floor")


def launch_conditions(model, center, shot):
    heading, duration, speed, vertical, lateral, height = shot
    target = center + [0., lateral, height]
    crossing_velocity = lane_rotation(heading) @ [speed * FRONT[0], 0., vertical]
    gravity = model.opt.gravity
    # Put the desired crossing exactly on the semi-implicit free-flight path.
    position = target - duration * crossing_velocity + .5 * gravity * duration * (duration - model.opt.timestep)
    velocity = crossing_velocity - gravity * duration
    minimum_height = model.geom("projectile").size[0] + .015
    if position[2] <= minimum_height:
        raise UnsafeFrontLaunch(position[2], minimum_height)
    return heading, position, velocity, target, crossing_velocity


def run_sequence(shots=SHOTS, *, output_name=None, seed=3201):
    model = build_scene("ball")
    data = home_data(model, POSTURES[30])
    center = capture_center(data).copy()
    launches = [launch_conditions(model, center, shot) for shot in shots]
    # Predict intersections with vertical planes from observations. This works
    # on either side of the apex without classifying the programmed launch.
    return run_observed_sequence(model, data, launches,
        trial_options=dict(horizontal_approach=FRONT, intercept_origin=center, heights=PLANES_M),
        release_after=1.55, output_name=output_name, seed=seed)


def validate_sequences():
    """Perturb each demonstration throw once per sequence with independent noise."""
    bounds = np.array([3., .002, .035, .03, .004, .007])
    sequences = []
    for seed in range(3341, 3345):
        rng = np.random.default_rng(seed)
        shots = np.asarray(SHOTS) + rng.uniform(-bounds, bounds, size=(len(SHOTS), len(bounds)))
        # Keep the same 2 ms launch grid used in the demonstration.
        shots[:, 1] = np.rint(shots[:, 1] / .002) * .002
        result = run_sequence(shots, seed=seed)
        sequences.append(dict(seed=seed, launcher_parameters=shots.tolist(), **result))
    totals = {key: sum(result[key] for result in sequences) for key in ("shots", "held", "qualified")}
    groups = {}
    for name in ("horizontal", "rising", "descending", "no_contact"):
        rows = [row for result in sequences for row in result["results"]
                if (row["incoming_direction"] or "no_contact") == name]
        groups[name] = dict(shots=len(rows), qualified=sum(row["qualified"] for row in rows))
    output = dict(**totals, groups=groups, sequences=sequences)
    (ROOT / "level_observed_validation.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(**totals, groups=groups)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="run 24 new perturbed throws")
    if parser.parse_args().validate:
        validate_sequences()
    else:
        run_sequence(output_name="level_observed_catch")
