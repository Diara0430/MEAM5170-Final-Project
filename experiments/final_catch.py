"""Single entry point for the final catching controllers (for integration, e.g. with a mobile base).

Two settings of the same controllers (``results/final``, ``results/perception_audit``):

  realizable   what hardware can provide: predictive contact for the arm filter, contact known
               20 ms late, hand reads no contact forces. Use this for integration and new claims.
  upper_bound  the archived final evaluation: simulator state after contact, zero-latency contact,
               per-contact forces. Use only to reproduce results/final.

Ball (60 g, 50 mm), with wind ``calm`` / ``steady`` / ``gust`` / ``strong``:
  rolling ``track_reserve_edge`` pipeline + WindTrack wind estimate + 0.08 m best-effort fallback +
  contact-triggered closure (``experiments/wind_rolling.py``).
Irregular objects (``box``, ``cylinder``, ``ellipsoid``, ``rock``, ``scan_*``), no wind:
  ``shape_catch`` ``support`` (torque-free pose forecast) + fingers closing 115 ms before the predicted
  arrival (``LeadClosure``).

During flight every camera frame also logs ``controllers.base_interface.base_request``: the
horizontal base motion that would bring the predicted intercept within 15 cm of the arm's home
capture point. The arm controller does not use it; it is the hand-off signal for a base controller.

  python -m experiments.final_catch --task ball --wind steady --seed 4001 --cases 0 1
  python -m experiments.final_catch --task scan_dog --seed 1301 --cases 0
No learning is used anywhere.
"""
import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import csv
from pathlib import Path

import numpy as np

from controllers import timing
from controllers.base_interface import base_request
from controllers.blind_hand import blind
from controllers.lead_closure import LeadClosure
from controllers.sphere_cage import SphereCageClosure
from experiments import shape_catch
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from experiments.wind_rolling import run as ball_run
from scene_setup.scene import SHAPES, build_scene

SETTINGS = {
    "realizable": dict(contact_detection_delay=.020, post_contact_object="predictive", blind=True),
    "upper_bound": dict(contact_detection_delay=0., post_contact_object="truth", blind=False),
}
WINDS = ("calm", "steady", "gust", "strong")
OBJECTS = tuple(s for s in SHAPES if s != "ball")


class BaseLog:
    """Observer only: base requests from the controller's own flight estimate, once per camera frame."""

    def __init__(self, center, radius):
        self.center, self.radius = center, radius
        self.requests = []
        self.last = None

    def __call__(self, model, data, info, observer=None, *_):
        if info["first_contact_s"] is not None or observer is None:
            return
        estimate = observer.estimate
        if estimate is None or estimate is self.last:
            return
        self.last = estimate
        request = base_request(estimate, self.center, radius=self.radius)
        if request is not None:
            self.requests.append((float(data.time), request))

    def summary(self):
        if not self.requests:
            return dict(base_needed=0, base_first_request_s=None, base_max_displacement_mm=None,
                        base_final_displacement_mm=None, predicted_crossing_s=None)
        needed = [(t, r) for t, r in self.requests if r.needed]
        final = self.requests[-1][1]
        return dict(base_needed=int(final.needed), base_first_request_s=needed[0][0] if needed else None,
                    base_max_displacement_mm=1000 * max(np.linalg.norm(r.displacement) for _, r in self.requests),
                    base_final_displacement_mm=1000 * float(np.linalg.norm(final.displacement)),
                    predicted_crossing_s=final.crossing_time)


def catch_ball(model, seed, case, start, velocity, duration, wind="calm", setting="realizable", *,
               camera="normal", base_radius=.15, record_frame=None):
    """One ball throw with the final ball controller. Returns the outcome row."""
    s = SETTINGS[setting]
    log = BaseLog(capture_center(initial(model)), base_radius)

    def record(m, d, info, *rest):
        log(m, d, info, *rest)
        if record_frame is not None:
            record_frame(m, d, info, *rest)

    row = ball_run(model, seed, case, start, velocity, duration, wind, "original", camera, "wind", .08,
                   hand_factory=blind(SphereCageClosure) if s["blind"] else None,
                   contact_detection_delay=s["contact_detection_delay"],
                   post_contact_object=s["post_contact_object"], record_frame=record)
    return dict(row, **log.summary(), setting=setting)


def catch_object(model, seed, case, start, velocity, shape, setting="realizable", *, camera="normal",
                 base_radius=.15, record_frame=None, object_policy="support"):
    """One irregular-object throw (no wind) with the final object controller."""
    s = SETTINGS[setting]
    log = BaseLog(capture_center(initial(model)), base_radius)

    def record(m, d, info, *rest):
        log(m, d, info, *rest)
        if record_frame is not None:
            record_frame(m, d, info, *rest)

    if object_policy not in ("support", "predictive_tight25"):
        raise ValueError("Unknown object policy")
    row = shape_catch.simulate(model, seed, case, start, velocity, camera, object_policy, shape=shape,
                               spins=(2., 5., 10.), hand_factory=blind(LeadClosure) if s["blind"] else LeadClosure,
                               grasp="early_close", contact_detection_delay=s["contact_detection_delay"],
                               post_contact_object=s["post_contact_object"], record_frame=record)
    return dict(row, **log.summary(), setting=setting)


KEEP = ("seed", "case", "scenario", "shape", "wind_profile", "setting", "contacted", "held", "qualified",
        "first_contact_s", "peak_accel", "peak_speed", "drift_mm", "base_needed", "base_first_request_s",
        "base_max_displacement_mm", "base_final_displacement_mm", "predicted_crossing_s")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=("ball",) + OBJECTS, required=True)
    parser.add_argument("--wind", choices=WINDS, default="calm", help="ball only")
    parser.add_argument("--setting", choices=tuple(SETTINGS), default="realizable")
    parser.add_argument("--object-policy", choices=("support", "predictive_tight25"), default="support")
    parser.add_argument("--camera", choices=("normal", "noisy"), default="normal")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--cases", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--base-radius", type=float, default=.15)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    timing.set_mode("fixed")
    model = build_scene(args.task)
    center = capture_center(initial(model))
    rows = []
    for case, start, velocity, duration, *_ in throws(center, model.opt.gravity, args.seed):
        if case not in args.cases:
            continue
        if args.task == "ball":
            row = catch_ball(model, args.seed, case, start, velocity, duration, args.wind, args.setting,
                             camera=args.camera, base_radius=args.base_radius)
        else:
            row = catch_object(model, args.seed, case, start, velocity, args.task, args.setting,
                               camera=args.camera, base_radius=args.base_radius, object_policy=args.object_policy)
        row = {k: row.get(k) for k in KEEP}
        row["case"] = case
        rows.append(row)
        move = row["base_final_displacement_mm"]
        print(f"{args.task} seed {args.seed} case {case} held {row['held']} qualified {row['qualified']} "
              f"peak_accel {float(row['peak_accel']):.1f} base move "
              f"{'-' if move is None else f'{move:.0f} mm'}", flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=KEEP)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
