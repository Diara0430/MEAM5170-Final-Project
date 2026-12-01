"""Paired studies against ``support``: catch geometry (``controllers/catch_geometry.py``) and
finger actuator limits (``scene_setup/finger_model.py``).

Every throw runs ``support`` and each preset in fixed timing with the same launch. Besides the
project's ``held`` and ``qualified`` scores, ``retained`` records whether the object is still
in the hand when the run ends (no floor contact, hand contact in the last 40 ms, centre within
150 mm of the palm), as in ``results/drop_timing``.
"""
import argparse
from functools import partial
import csv
from pathlib import Path

import mujoco
import numpy as np

from controllers import timing
from controllers.catch_geometry import catch_geometry
from controllers.lead_closure import LeadClosure
from experiments import shape_catch
from experiments.drop_timing import retained_at_end
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from scene_setup.finger_model import FINGERTIPS, GLOVE, PALM, ROOTS, set_contact_timeconst, set_finger_actuators, set_hand_padding
from scene_setup.scene import build_scene

PRESETS = {
    "support": dict(),
    "cx-25": dict(capture_offset_mm=(-25., 0.)),      # towards the palm centre / heel
    "cx+15": dict(capture_offset_mm=(15., 0.)),       # onto the finger roots
    "cy+20": dict(capture_offset_mm=(0., 20.)),       # towards the middle finger and thumb
    "cmid": dict(capture_offset_mm=(-25., 20.)),      # palm centre
    "h8": dict(heel_pitch_deg=8.),
    "h15": dict(heel_pitch_deg=15.),
    "cmid_h8": dict(capture_offset_mm=(-25., 20.), heel_pitch_deg=8.),
}
# Finger actuator presets (catch geometry nominal); "support" is the unmodified model.
FINGERS = {
    "t0.95": dict(torque=.95),               # LEAP_Hand_Sim URDF effort limit
    "t0.5": dict(torque=.5),
    "t0.3": dict(torque=.3),                 # ~550 mA current limit of the hardware
    "kp3_t0.95": dict(torque=.95, kp=3.),    # LEAP_Hand_Sim gains and limit
    "c0.008": dict(timeconst=.008),          # stiffer object-hand contact
    "c0.004": dict(timeconst=.004),          # stiffest admissible at the 2 ms step
    "c0.004_t0.95": dict(timeconst=.004, torque=.95),
    # Rigid links (0.004 s) with soft pads (0.02 s): stock LEAP (rubber fingertips) and a
    # palm pad added, plus a firmer pad (0.01 s).
    "pad_tips": dict(pads=FINGERTIPS),
    "pad_palm_tips": dict(pads=PALM+FINGERTIPS),
    "pad_palm_tips_firm": dict(pads=PALM+FINGERTIPS, pad_timeconst=.01),
    "pad_palm_roots_tips": dict(pads=PALM+ROOTS+FINGERTIPS),
    "glove": dict(pads=GLOVE),              # whole hand soft: should match the default model
    "glove0.01": dict(pads=GLOVE, pad_timeconst=.01),
    "glove0.008": dict(pads=GLOVE, pad_timeconst=.008),
}


def model_for(shape, preset):
    model = build_scene(shape)
    if preset not in FINGERS:
        return model
    options = dict(FINGERS[preset])
    timeconst = options.pop("timeconst", None)
    if timeconst is not None:
        set_contact_timeconst(model, timeconst)
    pads = options.pop("pads", None)
    if pads is not None:
        set_hand_padding(model, pads, pad_timeconst=options.pop("pad_timeconst", .02))
    return set_finger_actuators(model, **options)


# Hand closure variants (controllers/lead_closure.py), combined with a model preset as
# "<model>+<hand>", e.g. "glove0.01+lead40".
HANDS = {
    "lead20": dict(lead=.02),
    "lead40": dict(lead=.04),
    "lead70": dict(lead=.07),
    "lead100": dict(lead=.10),
    "lead130": dict(lead=.13),
    "lead160": dict(lead=.16),
    "lead200": dict(lead=.20),
    "fast70": dict(lead=0., closure_duration=.07),
    "lead40fast": dict(lead=.04, closure_duration=.07),
    # Arrival-time error robustness of the 130 ms default (positive error: closes later).
    **{f"lead130e{e:+d}": dict(lead=.13, arrival_error=e/1000) for e in (-30, -15, 15, 30)},
    **{f"lead130j{j}": dict(lead=.13, arrival_jitter=j/1000) for j in (15, 30)},
    "lead115": dict(lead=.115),
    "lead115j15": dict(lead=.115, arrival_jitter=.015),
}


def split(preset):
    model, _, hand = preset.partition("+")
    if model not in ("support", *PRESETS, *FINGERS) or (hand and hand not in HANDS):
        raise ValueError(f"Unknown preset {preset}")
    return model, hand or None


KEEP = ("seed", "scenario", "accepted", "contacted", "held", "qualified", "first_contact_s", "drift_mm",
        "peak_speed", "peak_accel", "joint_margin_rad", "force_fraction", "hold_rotation_deg", "spin_rad_s",
        "actual_tilt_deg", "qp_calls", "plans_applied")


def run(model, seed, case, p, v, shape, preset, profile="normal"):
    projectile, floor = model.geom("projectile").id, model.geom("floor").id
    local, floor_ms, loads = [], [None], []
    wrench = np.empty(6)

    def record(m, d, info, *_):
        if info["first_contact_s"] is None:
            return
        ms = 1000*(float(d.time)-info["first_contact_s"])
        palm = d.body("hand/palm_lower")
        rel = palm.xmat.reshape(3, 3).T @ (d.body("projectile").xpos-palm.xpos)
        touch = any(projectile in (c.geom1, c.geom2) and floor not in (c.geom1, c.geom2) for c in d.contact)
        local.append((ms, rel, touch))
        if ms >= 300:
            total = 0.
            for i, c in enumerate(d.contact):
                if projectile in (c.geom1, c.geom2) and floor not in (c.geom1, c.geom2) and c.efc_address >= 0:
                    mujoco.mj_contactForce(m, d, i, wrench)
                    total += max(0., wrench[0])
            loads.append(total)
        if info["floor"] and floor_ms[0] is None:
            floor_ms[0] = ms
    base, hand = split(preset)
    # Without a hand variant the model preset uses the contact-triggered closure ("original"),
    # so preset names keep the meaning they have in the archived CSVs.
    factory = None
    if hand is not None:
        spec = dict(HANDS[hand])
        if spec.get("arrival_jitter"):
            spec["jitter_seed"] = (seed, case, 71)
        factory = partial(LeadClosure, **spec)
    with catch_geometry(**PRESETS.get(base, {})):
        row = shape_catch.simulate(model, seed, case, p, v, profile, "support", shape=shape,
                                   spins=(2., 5., 10.), record_frame=record, hand_factory=factory,
                                   grasp="original" if factory is None else "early_close")
    out = dict(shape=shape, method=preset, profile=profile, **{k: row.get(k) for k in KEEP},
               floor_ms=floor_ms[0], **retained_at_end(local, floor_ms[0]),
               hold_load_median_N=float(np.median(loads)) if loads else None,
               hold_load_max_N=float(np.max(loads)) if loads else None,
               lead_steps=row.get("lead_steps"))
    out["retained_end"] = int(out["retained_end"] and row["contacted"])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", required=True, choices=("box", "cylinder", "ellipsoid", "rock"))
    parser.add_argument("--seeds", required=True, type=int, nargs="+")
    parser.add_argument("--presets", nargs="+", default=list(PRESETS), help="model preset, optionally +hand variant")
    parser.add_argument("--cases", type=int, nargs="*", help="restrict to these throw indices")
    parser.add_argument("--profile", choices=("normal", "noisy", "corrected"), default="normal")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    timing.set_mode("fixed")
    for preset in args.presets:
        split(preset)
    models = {preset: model_for(args.shape, split(preset)[0]) for preset in args.presets}
    model = build_scene(args.shape)
    center = capture_center(initial(model))
    rows = []
    for seed in args.seeds:
        for case, p, v, *_ in throws(center, model.opt.gravity, seed):
            if args.cases and case not in args.cases:
                continue
            for preset in args.presets:
                rows.append(run(models[preset], seed, case, p, v, args.shape, preset, args.profile))
            print(seed, case, [(r["method"], r["held"], r["retained_end"]) for r in rows[-len(args.presets):]],
                  flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
