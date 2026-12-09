"""Compare ball-derived rolling controllers on identical rotating cuboids and throws."""
import argparse
from collections import deque
from functools import partial
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from controllers.box_contact_grasp import ContactGrasp
from controllers.box_grasp import BoxGrasp
from controllers.box_rotation import BoxExtent, RotationTrack, as_wxyz, from_wxyz
from controllers.rigid_rotation import SupportExtent, TorqueFreeTrack, body_inertia
from controllers.palm_balance import PalmBalanceFilter
from controllers.predictive_window_filter import PredictiveWindowFilter
from controllers.robust_contact_filter import RobustContactFilter, TightenedContactFilter
from controllers.catch_approach import CatchApproach
from controllers.fixed_point_trim import FixedPointTrim
from controllers.impact_spot import ImpactSpot
from controllers.lead_closure import LeadClosure
from controllers.intercept_impact import InterceptImpact
from controllers.short_impact import ShortImpact
from controllers.wrist_onset import WristLeverAim
from controllers.wrist_preload import WristPreload
from controllers.velocity_selection import VelocitySelection
from experiments.contact_joint_replay import ContactTrace
from experiments.follow_through_ablation import save_csv
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from experiments.rolling_reach import compare
from experiments.rolling_success import StudyTrack
from scene_setup.scene import build_scene
from controllers import timing


METHODS = ("center", "pose", "euler", "support", "robust", "robust_wide", "robust_mean", "tight30", "tight25", "predictive_tight25", "balance", "balance_shadow", "extent", "single", "early_lock", "nonlinear", "stop",
           "trim", "short", "spot", "inertia", "preview", "rank", "prepare")


TRANSFER_METHODS = ("axis_lever", "axis_lever_shadow", "axis_preload")
CONTACT_GRASPS = ("tactile", "lead", "lead_tactile", "recapture")
PRESHAPES = {"middle_ring_open": (-.12, "original"), "middle_ring_curled": (.12, "original"),
             "middle_ring_open_tactile": (-.12, "tactile"), "middle_ring_curled_tactile": (.12, "tactile")}
# "early_close" (default): fingers start closing 115 ms before the predicted arrival
# (controllers/lead_closure.py, results/cushion). "original": closure starts at first contact,
# as in every result archived before results/cushion.
GRASPS = ("early_close", "original", "aperture", "aperture_slip", *CONTACT_GRASPS, *PRESHAPES,
          *(name+"_shadow" for name in (*CONTACT_GRASPS,*PRESHAPES)))


class BoxObserver(StudyTrack):
    def __init__(self, *args, seed, case, profile, use_pose, inertia=None, **kwargs):
        super().__init__(*args, seed=seed, case=case, profile=profile, **kwargs)
        rng = np.random.default_rng(np.random.SeedSequence([seed, case, 110]))
        noise = 1. if profile == "normal" else 2.
        # Same frames and fit either way; with the inertia, forecasts follow Euler's equations.
        self.rotation_track = (RotationTrack(rng, self.latency_s, noise) if inertia is None
                               else TorqueFreeTrack(rng, self.latency_s, noise, inertia))
        self.preview_rotation = self.rotation_track if use_pose else None


SPINS = (0., .8, 2., 3.)


def box_launch(seed, case, spins=SPINS):
    rng = np.random.default_rng(np.random.SeedSequence([seed, case, 420]))
    attitude = Rotation.random(random_state=rng)
    axis = rng.normal(size=3)
    spin = spins[(case//2 + seed) % len(spins)]
    return as_wxyz(attitude), spin*axis/np.linalg.norm(axis)


class ShapeAudit(ContactTrace):
    def __init__(self, model):
        super().__init__(model)
        self.history = deque(maxlen=60)
        self.error = self.future_error = self.position_error = None
        self.hold_reference = None
        self.max_rotation = None
        self.observed_contact = False
        self.travel = 0.
        self.home = None

    def record(self, model, data, info, observer, tracker):
        super().record(model, data, info, observer, tracker)
        t, onset = float(data.time), info["first_contact_s"]
        center = capture_center(data)
        if self.home is None:
            self.home = center
        if onset is None:
            self.travel = max(self.travel, np.linalg.norm(center-self.home))
            # Log near 50 Hz. Save a strictly pre-contact estimate for the 100 ms forecast.
            if round(t/model.opt.timestep) % round(.020/model.opt.timestep) == 1:
                r = observer.rotation_track.at(t)
                if r is not None and observer.estimate is not None:
                    # Store the tracker's own 100 ms forecast (constant-rate or torque-free).
                    self.history.append((t, r, observer.rotation_track.at(t+.100), observer.estimate))
            return
        actual = from_wxyz(data.joint("flight").qpos[3:])
        if not self.observed_contact:
            self.observed_contact = True
            estimated = observer.rotation_track.at(t)
            if estimated is not None:
                self.error = np.rad2deg((actual.inv()*estimated).magnitude())
            if self.history:
                stamp, rot, ahead, estimate = min(self.history, key=lambda x: abs(t-x[0]-.100))
                if abs(t-stamp-.100) <= .010001:
                    # Forecast for stamp + 100 ms; contact is within one camera tick of it.
                    predicted_rot = ahead
                    self.future_error = np.rad2deg((actual.inv()*predicted_rot).magnitude())
                    self.position_error = 1000*np.linalg.norm(data.joint("flight").qpos[:3]-estimate.at(t)[0])
        if t >= onset+.3-1e-10:
            palm = from_wxyz(data.body("hand/palm_lower").xquat)
            relative = palm.inv()*actual
            if self.hold_reference is None:
                self.hold_reference, self.max_rotation = relative, 0.
            angle = np.rad2deg((self.hold_reference.inv()*relative).magnitude())
            self.max_rotation = max(self.max_rotation, angle)

    def summary(self, row):
        return dict(**super().summary(row), palm_travel_mm=1000*self.travel,
                    onset_pose_error_deg=self.error, forecast_100ms_error_deg=self.future_error,
                    forecast_100ms_position_mm=self.position_error, hold_rotation_deg=self.max_rotation)


def simulate(model, seed, case, p, v, profile, method, *, grasp="early_close", record_frame=None,
             shape="box", spins=SPINS, balance=None, hand_factory=None, contact_detection_delay=0.,
             post_contact_object="truth", selector_factory=None, follow_through=None, approach=None,
             contact_prediction_observer=None):
    so = dict(launch_rotation=box_launch(seed, case, spins))
    if contact_prediction_observer is not None:
        so["contact_prediction_observer"] = contact_prediction_observer
    if contact_detection_delay:
        so["contact_detection_delay"] = contact_detection_delay
    if post_contact_object != "truth":
        so["post_contact_object"] = post_contact_object
    if follow_through is not None:
        so["follow_through"] = follow_through
    if approach is not None:
        so["approach"] = approach
    if method == "single":
        so["heights"] = (0.,)
    if method in ("nonlinear", "stop"):
        so["approach"] = CatchApproach(fraction=0. if method=="stop" else .30, nonlinear=method=="nonlinear")
    if method in ("rank", "prepare"):
        so["velocity_selection"] = VelocitySelection(prepare_early=method=="prepare")
    selector = {"axis_lever": WristLeverAim, "axis_lever_shadow": partial(WristLeverAim, shadow=True),
                "extent": BoxExtent, "support": SupportExtent, "robust": SupportExtent, "robust_wide": SupportExtent, "robust_mean": SupportExtent, "tight30": SupportExtent, "tight25": SupportExtent, "predictive_tight25": SupportExtent, "balance": SupportExtent, "balance_shadow": SupportExtent, "trim": FixedPointTrim, "short": ShortImpact,
                "spot": ImpactSpot, "inertia": partial(InterceptImpact, method="inertia"),
                "preview": partial(InterceptImpact, method="preview")}.get(method)
    observer = hand = None

    def sensor(*args, **kwargs):
        nonlocal observer
        observer = BoxObserver(*args, use_pose=method!="center",
                               inertia=body_inertia(model) if method in ("euler", "support", "robust", "robust_wide", "robust_mean", "tight30", "tight25", "predictive_tight25", "balance", "balance_shadow") else None, **kwargs)
        return observer

    if grasp in ("aperture", "aperture_slip"):
        def make_hand(model, actuators):
            nonlocal hand
            hand = BoxGrasp(model, actuators, observer, slip_feedback=grasp=="aperture_slip")
            return hand
        so["hand_controller_factory"] = make_hand
    elif grasp.removesuffix("_shadow") in (*CONTACT_GRASPS,*PRESHAPES):
        def make_hand(model, actuators):
            nonlocal hand
            name = grasp.removesuffix("_shadow")
            offset, policy = PRESHAPES.get(name, (0.,name))
            hand = ContactGrasp(model, actuators, policy, shadow=grasp.endswith("_shadow"), middle_ring_delta=offset)
            return hand
        so["hand_controller_factory"] = make_hand
    elif grasp == "early_close":
        if hand_factory is None:
            hand_factory = LeadClosure
    elif grasp != "original":
        raise ValueError("Unknown cuboid grasp")
    if hand_factory is not None:
        if grasp not in ("original", "early_close"):
            raise ValueError("hand_factory replaces the original or early_close grasp only")

        def make_custom(model, actuators):
            nonlocal hand
            hand = hand_factory(model, actuators)
            return hand
        so["hand_controller_factory"] = make_custom

    trace = ShapeAudit(model)

    def record(*args):
        trace.record(*args)
        if record_frame is not None:
            record_frame(*args)
    options = {}
    tracker = None
    if method in ("robust", "robust_wide", "robust_mean"):
        shift, tilt = (.010, 6.) if method == "robust_wide" else (.006, 4.)
        aggregate = "mean" if method == "robust_mean" else "worst"

        def make_tracker(*args, **kwargs):
            nonlocal tracker
            tracker = RobustContactFilter(*args, **kwargs, shift_m=shift, tilt_deg=tilt, aggregate=aggregate)
            return tracker
        options["tracker_type"] = make_tracker
    if method == "predictive_tight25":
        def make_tracker(*args, **kwargs):
            nonlocal tracker
            tracker = PredictiveWindowFilter(*args, **kwargs, tight=2.5, half_window=.020)
            return tracker
        options["tracker_type"] = make_tracker
    if method in ("tight30", "tight25"):
        bound = 3. if method == "tight30" else 2.5

        def make_tracker(*args, **kwargs):
            nonlocal tracker
            tracker = TightenedContactFilter(*args, **kwargs, tight=bound)
            return tracker
        options["tracker_type"] = make_tracker
    if method in ("balance", "balance_shadow"):
        def make_tracker(*args, **kwargs):
            nonlocal tracker
            tracker = PalmBalanceFilter(*args, **kwargs, shadow=method == "balance_shadow", **(balance or {}))
            return tracker
        options["tracker_type"] = make_tracker
    if method == "axis_preload":
        def make_tracker(*args, **kwargs):
            nonlocal tracker
            tracker = WristPreload(*args, **kwargs)
            return tracker
        options["tracker_type"] = make_tracker
    row = compare(model, seed, case, p, v, profile, "track_reserve", True,
                  record_frame=record, selector_factory=selector_factory or selector, sensor_type=sensor,
                  rule_name="stable4" if method=="early_lock" else "rolling", trial_options=so, **options)
    if tracker is not None:
        row.update(tracker.summary())
    if isinstance(hand, ContactGrasp) or (hand_factory is not None and hasattr(hand, "diagnostics")):
        row.update(hand.diagnostics())
    quat, omega = so["launch_rotation"]
    return dict(**row, **trace.summary(row), shape=shape, method=method, grasp=grasp,
                box_width_mm=None if not isinstance(hand, BoxGrasp) or hand.width is None else 1000*hand.width,
                slip_steps=hand.slip.active_steps if isinstance(hand, BoxGrasp) and hand.slip else 0,
                spin_rad_s=np.linalg.norm(omega), **{f"launch_q{i}": x for i,x in enumerate(quat)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--profile", choices=("normal","noisy","corrected"), required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS+TRANSFER_METHODS, required=True)
    parser.add_argument("--grasp", choices=GRASPS, default="early_close")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--shape", choices=("box", "cylinder", "ellipsoid", "rock"), default="box")
    parser.add_argument("--timing", choices=timing.MODES, default="measured",
                        help="fixed: no deadline is ever missed, so repeated runs agree")
    parser.add_argument("--spins", type=float, nargs="+", default=list(SPINS),
                        help="launch spin magnitudes (rad/s), cycled over the throws")
    args = parser.parse_args()
    timing.set_mode(args.timing)
    if len(set(args.methods)) != len(args.methods):
        parser.error("Specify each method once")
    model = build_scene(args.shape)
    center = capture_center(initial(model))
    rows = []
    for case, p, v, *_ in throws(center, model.opt.gravity, args.seed):
        shift = (args.seed+case) % len(args.methods)
        for method in args.methods[shift:]+args.methods[:shift]:
            rows.append(simulate(model, args.seed, case, p, v, args.profile, method, grasp=args.grasp,
                                 shape=args.shape, spins=tuple(args.spins)))
            rows[-1]["timing"] = args.timing
    columns = dict.fromkeys(k for r in rows for k in r)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_csv(args.output_dir/"trials.csv", [{**columns, **r} for r in rows])


if __name__ == "__main__":
    main()
