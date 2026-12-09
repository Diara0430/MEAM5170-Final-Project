"""Catching real scanned objects (Google Scanned Objects hulls) with diagnostics for generalization.

Objects are split before any tuning: ``DEV`` objects are used to analyse failures and design
changes, ``TEST`` objects only to check them. Each trial runs ``shape_catch.simulate`` (method
``support``) under a named configuration and records, besides the usual outcome:

  forces   peak hand normal force in the first 100 ms; median total and palm share of the hand
           normal load during the hold (>= 300 ms after first contact); mean number of loaded
           contact groups (index, middle, ring, thumb, palm; > 0.1 N)
  slip     median and 90th-percentile speed of the object centre in the palm frame during the hold,
           maximum drift, time the object leaves the hand (floor contact)
  fingers  per-finger flexion (sum of its joint angles) 300 ms after contact, as a fraction of the
           commanded closed pose: low values mean the object blocks the closure
  shape    bounding-box extents and principal inertias of the hull

Configurations (``CONFIGS``): ``realizable`` is the realizable final configuration (early closure
115 ms, predictive contact, contact detection 20 ms late, no tactile forces). No learning is used.

  python -m experiments.scanned_study --objects scan_dog --seeds 1301 --config realizable --output runs/scan/x.csv
"""
import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import csv
from functools import partial
from pathlib import Path

import mujoco
import numpy as np

from controllers import timing
from controllers.aperture_closure import ApertureClosure, object_thickness
from controllers.blind_hand import blind
from controllers.catch_geometry import catch_geometry
from controllers.catch_approach import CatchApproach
from controllers.cradle import CradleFollowThrough
from controllers.follow_through import FollowThrough
from controllers.rigid_rotation import InPalmShift
from controllers.hand import LeapHand
from controllers.lead_closure import LeadClosure
from controllers.hold_compliance import HoldComplianceClosure
from controllers.hold_force_cap import HoldForceCapClosure
from controllers.hold_tactile_reference import HoldTactileReference
from experiments import shape_catch
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from scene_setup.scene import SCANNED_SHAPES, build_scene

# Fixed before any run: alternate objects of each shape family between the two sets.
DEV = ("scan_dog", "scan_lion", "scan_dino", "scan_android", "scan_shark", "scan_hammer_ball", "scan_rattle", "scan_snail")
TEST = ("scan_elephant", "scan_squirrel", "scan_rhino", "scan_triceratops", "scan_yoshi", "scan_dipper", "scan_kong", "scan_ladybug")
assert sorted(DEV + TEST) == sorted(SCANNED_SHAPES)

CONFIGS = {
    "realizable": dict(hand=partial(blind(LeadClosure)), delay=.020, after="predictive"),
    **{f"hold_g{int(scale*100)}_t{int(delay*1000)}":
       dict(hand=partial(blind(HoldComplianceClosure), hold_delay=delay, gain_scale=scale), delay=.020, after="predictive")
       for scale in (.5, .75) for delay in (.15, .30)},
    "hold_cap": dict(hand=partial(blind(HoldForceCapClosure)), delay=.020, after="predictive"),
    "tactile_reference_base": dict(hand=partial(LeadClosure), delay=0., after="truth"),
    "hold_tactile_reference": dict(hand=partial(HoldTactileReference, upper_bound=True), delay=0., after="truth"),
    # Size-adaptive aperture (controllers/aperture_closure.py), designed on DEV objects only.
    "aperture": dict(hand=partial(blind(ApertureClosure)), delay=.020, after="predictive"),
    "aperture_index": dict(hand=partial(blind(ApertureClosure), fingers=("index",)), delay=.020, after="predictive"),
    "aperture_thumb": dict(hand=partial(blind(ApertureClosure), fingers=("thumb",)), delay=.020, after="predictive"),
    "aperture_late": dict(hand=partial(blind(ApertureClosure), start=.25), delay=.020, after="predictive"),
    # Catch point moved towards the fingers (palm +x), controllers/catch_geometry.py; DEV only.
    **{f"cx{d}": dict(hand=partial(blind(LeadClosure)), delay=.020, after="predictive", geometry=dict(capture_offset_mm=(d, 0)))
       for d in (15, 30, 45)},
    # Size-adaptive catch point: offset towards the fingers grows as the object gets thinner,
    # alpha = clip((50 mm - thickness) / 40 mm, 0, 1) as in ApertureClosure; DEV only.
    "cxa15": dict(hand=partial(blind(LeadClosure)), delay=.020, after="predictive",
                  offset=lambda alpha: 15. * alpha),
    "cxa25": dict(hand=partial(blind(LeadClosure)), delay=.020, after="predictive",
                  offset=lambda alpha: min(15., 25. * alpha)),
    # Pose-based in-palm shift (controllers/rigid_rotation.InPalmShift): uses the forecast
    # orientation at the intercept, not a fixed object size; DEV only.
    "pose": dict(hand=partial(blind(LeadClosure)), delay=.020, after="predictive",
                 selector=partial(InPalmShift, gain=1.)),
    "pose_half": dict(hand=partial(blind(LeadClosure)), delay=.020, after="predictive",
                      selector=partial(InPalmShift, gain=.5)),
    # Post-catch cradle (controllers/cradle.py): wrist tilts back (finger end down) and the palm
    # pushes forward (towards the heel side) while the arm stops; DEV only.
    "cradle": dict(hand=partial(blind(LeadClosure)), delay=.020, after="predictive", cradle=dict(tilt=.15, push=.03)),
    "cradle_tilt": dict(hand=partial(blind(LeadClosure)), delay=.020, after="predictive", cradle=dict(tilt=.15, push=0.)),
    "cradle_push": dict(hand=partial(blind(LeadClosure)), delay=.020, after="predictive", cradle=dict(tilt=0., push=.03)),
    "cradle_big": dict(hand=partial(blind(LeadClosure)), delay=.020, after="predictive", cradle=dict(tilt=.30, push=.05)),
    "cradle_reverse": dict(hand=partial(blind(LeadClosure)), delay=.020, after="predictive", cradle=dict(tilt=-.15, push=-.03)),
    "cradle_late": dict(hand=partial(blind(LeadClosure)), delay=.020, after="predictive",
                        cradle=dict(tilt=.15, push=.03, delay=.30, acceleration=1.5)),
    # From the catching literature (results/scanned): the impact impulse scales with the hand-object
    # relative velocity (IMA-Catcher, arXiv:2506.20801, Eq. 4), so match more of the object's
    # velocity at contact; and cushion longer after contact (IMA-Catcher post-catch deceleration
    # over ~0.1 m / 0.15-0.2 s; AthenaZero soft along the impact direction). DEV only.
    "vm45": dict(hand=partial(blind(LeadClosure)), delay=.020, after="predictive", approach=.45),
    "vm60": dict(hand=partial(blind(LeadClosure)), delay=.020, after="predictive", approach=.60),
    "cushion": dict(hand=partial(blind(LeadClosure)), delay=.020, after="predictive",
                    stop=dict(acceleration_limit=2., minimum_time=.35)),
    "vm45_cushion": dict(hand=partial(blind(LeadClosure)), delay=.020, after="predictive", approach=.45,
                         stop=dict(acceleration_limit=2., minimum_time=.35)),
}
ORIGINAL = ("box", "cylinder", "ellipsoid", "rock")   # regression check, not used for design
GROUPS = ("index", "middle", "ring", "thumb", "palm")
HOLD = .30


class Diagnostics:
    """Observer only: reads the simulator state after each physics step; never feeds control."""

    def __init__(self, model, *, per_group=False):
        hand = LeapHand(model)
        self.closed = hand.closed
        self.qadr = np.array([model.jnt_qposadr[model.actuator_trnid[a, 0]] for a in hand.ids])
        self.projectile = model.geom("projectile").id
        palm = model.body("hand/palm_lower").id
        joint_group = {model.actuator_trnid[a, 0]: i // 4 for i, a in enumerate(hand.ids)}
        self.group = {}
        for geom, body in enumerate(model.geom_bodyid):
            b = body
            while b not in (palm, 0):
                if model.body_jntnum[b] and model.body_jntadr[b] in joint_group:
                    self.group[geom] = joint_group[model.body_jntadr[b]]
                    break
                b = model.body_parentid[b]
            else:
                if b == palm:
                    self.group[geom] = 4
        self.wrench = np.empty(6)
        self.contact = None
        self.impact = 0.
        self.loads, self.palm_share, self.loaded_groups, self.speeds = [], [], [], []
        self.group_loads = [[] for _ in GROUPS]
        self.group_ratios = [[] for _ in GROUPS]
        self.per_group = per_group
        self.flex = None
        self.previous = None

    def __call__(self, model, data, info, *_):
        onset = info["first_contact_s"]
        if onset is None:
            return
        now = float(data.time)
        load = np.zeros(5)
        ratio = np.full(5, np.nan) if self.per_group else None
        for i, c in enumerate(data.contact):
            if self.projectile not in (c.geom1, c.geom2) or c.efc_address < 0:
                continue
            group = self.group.get(c.geom2 if c.geom1 == self.projectile else c.geom1)
            if group is None:
                continue
            mujoco.mj_contactForce(model, data, i, self.wrench)
            load[group] += max(0., self.wrench[0])
            if self.per_group and self.wrench[0] >= .1 and c.friction[0] > 0.:
                value = float(np.hypot(self.wrench[1], self.wrench[2]) / (c.friction[0] * self.wrench[0]))
                ratio[group] = value if not np.isfinite(ratio[group]) else max(ratio[group], value)
        palm = data.body("hand/palm_lower")
        rel = palm.xmat.reshape(3, 3).T @ (data.body("projectile").xpos - palm.xpos)
        if now - onset < .1:
            self.impact = max(self.impact, load.sum())
        if self.flex is None and now - onset >= HOLD - 1e-9:
            q = data.qpos[self.qadr]
            self.flex = [float(q[4*f:4*f+4].sum() / self.closed[4*f:4*f+4].sum()) for f in range(4)]
        if now - onset >= HOLD and load.sum() > 0:
            if self.per_group:
                for group in range(len(GROUPS)):
                    self.group_loads[group].append(float(load[group]))
                    if np.isfinite(ratio[group]):
                        self.group_ratios[group].append(float(ratio[group]))
            self.loads.append(load.sum())
            self.palm_share.append(load[4] / load.sum())
            self.loaded_groups.append(int((load > .1).sum()))
            if self.previous is not None:
                self.speeds.append(1000 * np.linalg.norm(rel - self.previous) / model.opt.timestep)
        self.previous = rel

    def summary(self):
        med = lambda x: float(np.median(x)) if x else None
        out = dict(impact_peak_N=self.impact, hold_load_median_N=med(self.loads),
                   hold_palm_share=med(self.palm_share),
                   hold_loaded_groups=float(np.mean(self.loaded_groups)) if self.loaded_groups else None,
                   hold_slip_median_mm_s=med(self.speeds),
                   hold_slip_p90_mm_s=float(np.percentile(self.speeds, 90)) if self.speeds else None)
        for name, value in zip(GROUPS[:4], self.flex or [None] * 4):
            out[f"flex_{name}"] = value
        if self.per_group:
            for group, name in enumerate(GROUPS):
                out[f"hold_{name}_normal_N"] = med(self.group_loads[group])
                out[f"hold_{name}_friction_ratio"] = med(self.group_ratios[group])
        return out


def shape_features(model):
    body = model.body("projectile").id
    geom = model.geom("projectile").id
    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        extents = np.sort(np.ptp(model.mesh_vert[start:start + count], axis=0))[::-1] * 1000
    else:
        extents = np.full(3, np.nan)
    inertia = np.sort(model.body_inertia[body])
    return dict(extent_long_mm=extents[0], extent_mid_mm=extents[1], extent_short_mm=extents[2],
                inertia_ratio=float(inertia[0] / inertia[2]))


KEEP = ("seed", "scenario", "accepted", "contacted", "held", "qualified", "first_contact_s", "drift_mm",
        "peak_speed", "peak_accel", "joint_margin_rad", "force_fraction", "spin_rad_s", "measured_fraction", "contact_ball_speed", "median_palm_shift_mm",
        "median_support_shift_mm")


def run(model, seed, case, p, v, shape, config, *, per_group=False):
    spec = CONFIGS[config]
    diag = Diagnostics(model, per_group=per_group)
    floor_ms = [None]

    def record(m, d, info, *rest):
        diag(m, d, info, *rest)
        if info["floor"] and floor_ms[0] is None and info["first_contact_s"] is not None:
            floor_ms[0] = 1000 * (float(d.time) - info["first_contact_s"])

    geometry = dict(spec.get("geometry", {}))
    if "offset" in spec:
        alpha = float(np.clip((.050 - object_thickness(model)) / .040, 0., 1.))
        geometry["capture_offset_mm"] = (spec["offset"](alpha), 0.)
    with catch_geometry(**geometry):
        row = shape_catch.simulate(model, seed, case, p, v, "normal", "support", shape=shape, spins=(2., 5., 10.),
                                   hand_factory=spec["hand"], grasp="early_close",
                                   contact_detection_delay=spec["delay"], post_contact_object=spec["after"],
                                   record_frame=record, selector_factory=spec.get("selector"),
                                   follow_through=(CradleFollowThrough(model=model, **spec["cradle"]) if "cradle" in spec
                                                   else FollowThrough(**spec["stop"]) if "stop" in spec else None),
                                   approach=CatchApproach(fraction=spec["approach"]) if "approach" in spec else None)
    split = "dev" if shape in DEV else "test" if shape in TEST else "original"
    return dict(shape=shape, split=split, config=config,
                **{k: row.get(k) for k in KEEP}, floor_ms=floor_ms[0], **diag.summary(), **shape_features(model))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objects", nargs="+", choices=SCANNED_SHAPES + ORIGINAL, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--config", nargs="+", choices=tuple(CONFIGS), default=["realizable"])
    parser.add_argument("--cases", type=int, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    timing.set_mode("fixed")
    rows = []
    for shape in args.objects:
        model = build_scene(shape)
        center = capture_center(initial(model))
        for seed in args.seeds:
            for case, p, v, *_ in throws(center, model.opt.gravity, seed):
                if args.cases is not None and case not in args.cases:
                    continue
                for config in args.config:
                    row = run(model, seed, case, p, v, shape, config)
                    rows.append(row)
                    print(shape, seed, case, config, "held", row["held"], "qualified", row["qualified"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
