"""Paired study of drift-feedback palm tilt (``controllers/palm_balance.py``) against ``support``.

Every throw is run with ``support`` and with each balance preset in fixed timing, so the
pairs share launch, spin and first contact. Outputs one row per (throw, method).
"""
import argparse
import csv
from pathlib import Path

from controllers import timing
from experiments import shape_catch
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from scene_setup.scene import build_scene

PRESETS = {
    "b8": dict(),                                                    # kp 7, kd 1.5, 8 deg, from 300 ms
    "b12": dict(kp=10., kd=2., max_tilt_deg=12.),
    "b8early": dict(start_s=.15),
    "b8soft": dict(kp=4., kd=1., max_tilt_deg=8.),
    "b12early": dict(kp=10., kd=2., max_tilt_deg=12., start_s=.15),
}
KEEP = ("seed", "scenario", "accepted", "contacted", "held", "qualified", "physical_hold", "first_contact_s",
        "drift_mm", "peak_speed", "peak_accel", "joint_margin_rad", "force_fraction", "hold_rotation_deg",
        "spin_rad_s", "balance_steps", "balance_max_command_tilt_deg", "balance_max_palm_tilt_deg",
        "balance_max_error_mm")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", required=True, choices=("box", "cylinder", "ellipsoid", "rock"))
    parser.add_argument("--seeds", required=True, type=int, nargs="+")
    parser.add_argument("--presets", nargs="+", default=list(PRESETS), choices=list(PRESETS))
    parser.add_argument("--no-baseline", action="store_true", help="skip the support runs")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    timing.set_mode("fixed")
    model = build_scene(args.shape)
    center = capture_center(initial(model))
    methods = ([] if args.no_baseline else [("support", "support", None)]) + \
              [(name, "balance", PRESETS[name]) for name in args.presets]
    rows = []
    for seed in args.seeds:
        for case, p, v, *_ in throws(center, model.opt.gravity, seed):
            for label, method, params in methods:
                row = shape_catch.simulate(model, seed, case, p, v, "normal", method, shape=args.shape,
                                           spins=(2., 5., 10.), balance=params)
                rows.append(dict(shape=args.shape, method=label, **{k: row.get(k) for k in KEEP}))
            print(seed, case, [(r["method"], r["held"], r["qualified"]) for r in rows[-len(methods):]], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
