"""Paired study of catch point and heel pitch (``controllers/catch_geometry.py``) against ``support``.

Every throw runs ``support`` and each preset in fixed timing with the same launch. Besides the
project's ``held`` and ``qualified`` scores, ``retained`` records whether the object is still
in the hand when the run ends (no floor contact, hand contact in the last 40 ms, centre within
150 mm of the palm), as in ``results/drop_timing``.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from controllers import timing
from controllers.catch_geometry import catch_geometry
from experiments import shape_catch
from experiments.drop_timing import retained_at_end
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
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
KEEP = ("seed", "scenario", "accepted", "contacted", "held", "qualified", "first_contact_s", "drift_mm",
        "peak_speed", "peak_accel", "joint_margin_rad", "force_fraction", "hold_rotation_deg", "spin_rad_s",
        "actual_tilt_deg", "qp_calls", "plans_applied")


def run(model, seed, case, p, v, shape, preset):
    projectile, floor = model.geom("projectile").id, model.geom("floor").id
    local, floor_ms = [], [None]

    def record(m, d, info, *_):
        if info["first_contact_s"] is None:
            return
        ms = 1000*(float(d.time)-info["first_contact_s"])
        palm = d.body("hand/palm_lower")
        rel = palm.xmat.reshape(3, 3).T @ (d.body("projectile").xpos-palm.xpos)
        touch = any(projectile in (c.geom1, c.geom2) and floor not in (c.geom1, c.geom2) for c in d.contact)
        local.append((ms, rel, touch))
        if info["floor"] and floor_ms[0] is None:
            floor_ms[0] = ms
    with catch_geometry(**PRESETS[preset]):
        row = shape_catch.simulate(model, seed, case, p, v, "normal", "support", shape=shape,
                                   spins=(2., 5., 10.), record_frame=record)
    out = dict(shape=shape, method=preset, **{k: row.get(k) for k in KEEP},
               floor_ms=floor_ms[0], **retained_at_end(local, floor_ms[0]))
    out["retained_end"] = int(out["retained_end"] and row["contacted"])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", required=True, choices=("box", "cylinder", "ellipsoid", "rock"))
    parser.add_argument("--seeds", required=True, type=int, nargs="+")
    parser.add_argument("--presets", nargs="+", default=list(PRESETS), choices=list(PRESETS))
    parser.add_argument("--cases", type=int, nargs="*", help="restrict to these throw indices")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    timing.set_mode("fixed")
    model = build_scene(args.shape)
    center = capture_center(initial(model))
    rows = []
    for seed in args.seeds:
        for case, p, v, *_ in throws(center, model.opt.gravity, seed):
            if args.cases and case not in args.cases:
                continue
            for preset in args.presets:
                rows.append(run(model, seed, case, p, v, args.shape, preset))
            print(seed, case, [(r["method"], r["held"], r["retained_end"]) for r in rows[-len(args.presets):]],
                  flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
