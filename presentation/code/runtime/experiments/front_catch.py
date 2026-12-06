"""Low-arc front catch with a fixed base, vertical interception planes and the existing arm/hand controller."""
import argparse
import csv
import json

import numpy as np
from scipy.spatial.transform import Rotation

from controllers.box_rotation import as_wxyz
from experiments.learned_velocity_match import ROOT
from experiments.observed_long_arc import capture_center
from experiments.rolling_reach import compare
from experiments.shape_catch import BoxObserver
from scene_setup.scene import build_scene


FRONT = np.array([-1., 0., 0.])
TARGET = np.array([.58, -.03, .64])
PLANES_M = (-.030, -.015, 0., .015, .030)
POSTURES = {
    20: (-.02584526, .24895911, -.01776922, 1.33515745, -.05257887, -.83477585, .05416620),
    30: (-.02466107, .38235186, -.01509552, 1.47196274, -.03631453, -1.00552318, .04367586),
    40: (-.02415629, .52742391, -.01284068, 1.65458379, -.02480955, -1.14269834, .03795309),
}
PILOT = 2961
VALIDATION = range(2971, 2977)
VALIDATION_ANGLE = 40


def launches(gravity, seed, *, pilot=False):
    rng = np.random.default_rng(seed)
    for case in range(8):
        flight = rng.uniform(.34, .375)
        inward = rng.uniform(1.05, 1.50)
        vertical = rng.uniform(.52, .76)
        target = TARGET + [0., rng.uniform(-.034, .034), rng.uniform(-.023, .023)]
        lateral = rng.uniform(-.11, .11)
        terminal = inward * FRONT + [0., lateral, -vertical]
        start = target - terminal * flight + .5 * gravity * flight**2
        velocity = terminal - gravity * flight
        attitude = Rotation.from_euler("xyz", rng.uniform(-.18, .18, 3))
        spin = np.array([0., 0., rng.uniform(-1.2, 1.2)])
        profile = ("normal", "normal", "noisy")[case % 3]
        if pilot and case == 0:
            target = TARGET.copy()
            flight = .36
            terminal = np.array([-1.20, 0., -.60])
            start = target - terminal * flight + .5 * gravity * flight**2
            velocity = terminal - gravity * flight
            attitude, spin = Rotation.identity(), np.zeros(3)
        assert start[2] > .10
        yield case, start, velocity, (as_wxyz(attitude), spin), profile, target, terminal, flight


def run(model, seed, shot, angle, record=None):
    case, p, v, rotation, profile, target, terminal, expected_t = shot
    start_capture, velocity_before_touch, prior_velocity = None, None, None
    arm_travel = 0.

    def measure(m, data, info, observer, tracker):
        nonlocal start_capture, velocity_before_touch, prior_velocity, arm_travel
        if info["first_contact_s"] is None:
            palm = capture_center(data)
            if start_capture is None:
                start_capture = palm.copy()
            arm_travel = max(arm_travel, float(np.linalg.norm(palm - start_capture)))
            prior_velocity = data.joint("flight").qvel[:3].copy()
        elif velocity_before_touch is None:
            velocity_before_touch = prior_velocity
        if record is not None:
            record(m, data, info, observer, tracker)

    result = compare(
        model, seed, case, p, v, profile, "track_reserve", False,
        sensor_type=lambda *args, **kwargs: BoxObserver(*args, use_pose=True, **kwargs), record_frame=measure,
        trial_options=dict(launch_rotation=rotation, initial_arm_q=POSTURES[angle],
                           horizontal_approach=FRONT, heights=PLANES_M),
    )
    checks = (result["peak_speed"] <= 1., result["peak_accel"] <= 4., result["joint_margin_rad"] >= 0.,
              result["force_fraction"] <= 1.000001)
    if bool(result["held"] and all(checks)) != bool(result["qualified"]):
        raise ValueError("Front catch qualification mismatch")
    return dict(
        seed=seed, case=case, profile=profile, palm_tilt_deg=angle,
        expected_contact_s=expected_t, expected_forward_m_s=-terminal[0], expected_vertical_m_s=terminal[2],
        start_x_m=p[0], start_y_m=p[1], start_z_m=p[2], target_y_m=target[1], target_z_m=target[2],
        contact_s=result["first_contact_s"], held=result["held"], qualified=result["qualified"],
        actual_forward_m_s=None if velocity_before_touch is None else -float(velocity_before_touch[0]),
        actual_vertical_m_s=None if velocity_before_touch is None else float(velocity_before_touch[2]),
        precontact_palm_travel_m=arm_travel,
        peak=result["peak_accel"], speed=result["peak_speed"], margin=result["joint_margin_rad"],
        force=result["force_fraction"], plans=result["plans_applied"], qp_overruns=result["qp_overruns"],
        near_overruns=result["near_overruns"],
    )


def batch(stage, seeds, angle=None):
    model = build_scene("box")
    for seed in seeds:
        path = ROOT / f"front_catch_{stage}_{seed}.csv"
        if path.exists():
            continue
        partial = path.with_suffix(".partial")
        with partial.open("x", newline="", encoding="utf-8") as stream:
            writer = None
            for shot in launches(model.opt.gravity, seed, pilot=stage == "pilot"):
                for tilt in POSTURES if stage == "pilot" else (angle,):
                    row = run(model, seed, shot, tilt)
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                    print(seed, row["case"], tilt, row["plans"], row["held"], row["qualified"],
                          round(row["peak"], 2), flush=True)
        partial.rename(path)


def summarize():
    rows = {}
    for seed in VALIDATION:
        with (ROOT / f"front_catch_fresh_{seed}.csv").open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                key = int(row["seed"]), int(row["case"])
                if key in rows or key[0] != seed:
                    raise ValueError("Duplicate or misplaced front catch")
                rows[key] = row
    if set(rows) != {(s, c) for s in VALIDATION for c in range(8)}:
        raise ValueError("Missing front-catch data")
    values = list(rows.values())
    angles = {int(r["palm_tilt_deg"]) for r in values}
    if len(angles) != 1:
        raise ValueError("Mixed validation postures")
    result = dict(
        throws=len(values), palm_tilt_deg=angles.pop(),
        contacted=sum(bool(r["contact_s"]) for r in values),
        with_plan=sum(int(r["plans"]) > 0 for r in values),
        **{k: sum(int(r[k]) for r in values) for k in ("held", "qualified", "qp_overruns", "near_overruns")},
        held_accel_exceeded=sum(int(r["held"]) and float(r["peak"]) > 4. for r in values),
    )
    for col in ("expected_forward_m_s", "expected_vertical_m_s", "start_x_m", "start_z_m", "target_y_m", "target_z_m"):
        vals = [float(r[col]) for r in values]
        result[col] = [min(vals), max(vals)]
    for col in ("actual_forward_m_s", "actual_vertical_m_s", "precontact_palm_travel_m"):
        vals = [float(r[col]) for r in values if r[col]]
        result[col] = [min(vals), max(vals)] if vals else None
    result["median_precontact_palm_travel_m"] = float(np.median([float(r["precontact_palm_travel_m"]) for r in values]))
    (ROOT / "front_catch_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "fresh", "summary"))
    parser.add_argument("seeds", type=int, nargs="*")
    args = parser.parse_args()
    if args.stage == "summary":
        summarize()
    elif args.stage == "pilot":
        batch("pilot", (PILOT,))
    else:
        if not set(args.seeds) <= set(VALIDATION):
            parser.error("Seed is outside the frozen validation partition")
        batch("fresh", args.seeds or VALIDATION, VALIDATION_ANGLE)
