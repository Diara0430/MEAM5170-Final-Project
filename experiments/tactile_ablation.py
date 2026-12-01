"""Perception ablation of the final configurations: contact-detection latency and no tactile forces.

The final controllers learn of first contact on the very step it happens and read noise-free
per-contact forces (``results/perception_audit``, items 6-8). This study reruns the final
configurations of ``results/final`` (same seeds 4001-4012, normal camera, fixed timing) with

  d10, d20      controllers learn of contact 10 / 20 ms late (``run_case(contact_detection_delay)``),
                about the latency of a tactile pad or a motor-current spike detector
  blind         hand controller reads no contact forces (``controllers/blind_hand.blind``)
  blind_d20     both: only a delayed contact flag, e.g. from arm motor currents
  hidden        after contact the arm tracker's one-step model no longer sees the simulator object
  pred_*        predictive contact (``run_case(post_contact_object="predictive")``): the arm tracker
                uses a model object synced to the camera estimate until it touches the hand in the
                model, then integrated by the model; the arm brakes at that predicted contact

Ball: ``wind_rolling`` final pipeline (wind estimate, 0.08 m fallback, contact-triggered closure).
Objects: ``shape_catch`` ``support`` with ``LeadClosure`` (115 ms). The zero-latency reference is
the archived final run (bitwise reproducible). No learning is used.
"""
import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
from pathlib import Path

from controllers import timing
from controllers.blind_hand import blind
from controllers.lead_closure import LeadClosure
from controllers.sphere_cage import SphereCageClosure
from experiments import shape_catch
from experiments.follow_through_ablation import save_csv
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from experiments.wind_rolling import run as ball_run
from scene_setup.scene import build_scene

# name: (blind hand, contact detection delay s, what the arm tracker knows about the object after contact)
VARIANTS = {"d0": (False, 0., "truth"), "d10": (False, .010, "truth"), "d20": (False, .020, "truth"),
            "blind": (True, 0., "truth"), "blind_d20": (True, .020, "truth"),
            "hidden": (False, 0., "hidden"), "pred_d0": (False, 0., "predictive"),
            "pred_d20": (False, .020, "predictive"), "pred_blind_d20": (True, .020, "predictive")}
DEFAULT = ("d10", "d20", "blind", "blind_d20")
KEEP = ("seed", "scenario", "case", "accepted", "contacted", "held", "qualified", "first_contact_s", "drift_mm",
        "peak_speed", "peak_accel", "joint_margin_rad", "force_fraction", "close_s", "wind_profile", "spin_rad_s")


def ball(seeds, variants, cases):
    model = build_scene("ball")
    center = capture_center(initial(model))
    for seed in seeds:
        for case, start, velocity, duration, *_ in throws(center, model.opt.gravity, seed):
            if cases is not None and case not in cases:
                continue
            for profile in ("calm", "steady", "gust"):
                for name in variants:
                    is_blind, delay, after = VARIANTS[name]
                    row = ball_run(model, seed, case, start, velocity, duration, profile, "original", "normal", "wind",
                                   .08, hand_factory=blind(SphereCageClosure) if is_blind else None,
                                   contact_detection_delay=delay, post_contact_object=after)
                    yield dict(task="ball", condition=profile, variant=name, **{k: row.get(k) for k in KEEP})


def objects(shape, seeds, variants, cases):
    model = build_scene(shape)
    center = capture_center(initial(model))
    for seed in seeds:
        for case, p, v, *_ in throws(center, model.opt.gravity, seed):
            if cases is not None and case not in cases:
                continue
            for name in variants:
                is_blind, delay, after = VARIANTS[name]
                hand = blind(LeadClosure) if is_blind else LeadClosure
                row = shape_catch.simulate(model, seed, case, p, v, "normal", "support", shape=shape,
                                           spins=(2., 5., 10.), hand_factory=hand, grasp="early_close",
                                           contact_detection_delay=delay, post_contact_object=after)
                yield dict(task=shape, condition="-", variant=name, **{k: row.get(k) for k in KEEP})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("ball", "box", "cylinder", "ellipsoid", "rock"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=list(DEFAULT),
                        help="d0 reruns the archived zero-latency configuration (reproduction check)")
    parser.add_argument("--cases", type=int, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    timing.set_mode("fixed")
    rows = []
    source = (ball(args.seeds, args.variants, args.cases) if args.task == "ball"
              else objects(args.task, args.seeds, args.variants, args.cases))
    for row in source:
        rows.append(row)
        print(row["task"], row["seed"], row["case"] if row["case"] is not None else row["scenario"], row["condition"],
              row["variant"], "held", row["held"], "qualified", row["qualified"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_csv(args.output, rows)


if __name__ == "__main__":
    main()
