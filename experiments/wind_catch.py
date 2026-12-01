"""Paired wind study: open-loop vs. replanning vs. disturbance-aware replanning.

Every throw is run once per observer with the same launch, wind and camera noise:
  frozen  - first ballistic estimate only (open-loop ball forecast; the arm MPC still runs)
  ls      - sliding-window least squares with known gravity, replanned every 20 ms (default)
  gated   - WindGatedObserver: gravity-only unless a windowed likelihood-ratio test finds a
            persistent wind; the MPC then predicts with g + a_w
  kf      - Kalman filter over [p, v, a_w]; the MPC predicts with g + a_w
The wind is a world-frame force on the projectile applied by the environment only, sized by
the ball shift it causes at the nominal catch time (see experiments/wind_profiles.py).
The controller configuration matches experiments/observed_long_arc.py (seven heights).

  python experiments/wind_catch.py --output-dir results/wind_catch --seeds 950 951 952
  python experiments/wind_catch.py --output-dir results/wind_catch_smoke --smoke
  python experiments/wind_catch.py --output-dir results/wind_reach --profiles strong --observers ls gated
"""
import argparse
import os
from pathlib import Path
import sys

# The MPC has a 20 ms wall-clock budget. Multithreaded BLAS on these small matrices is
# slower than one thread on many-core machines and turns most solves into overruns, so
# pin it before numpy loads (an explicit environment setting still wins).
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from controllers.catch_approach import CatchApproach
from controllers.catching_mpc import CatchingMPC
from controllers.discrete_arm_filter import DiscreteArmFilter
from controllers.disturbance_observer import DisturbanceObserver, WindGatedObserver
from controllers.ball_observer import BallObserver
from controllers.follow_through import FollowThrough
from controllers.lead_closure import LeadClosure
from controllers.sphere_cage import SphereCageClosure
from experiments.contact_impulse import write_rows
from experiments.intercept_tracking import initial
from experiments.mpc_ball_catch import run_case
from experiments.observed_long_arc import STRATEGIES, capture_center, throws
from experiments.wind_profiles import (DEFAULT_PROFILES, PROFILES, FrozenObserver, WindForce,
                                      equivalent_wind_speed, paired_comparison, wilson, wind_for)
from scene_setup.scene import build_scene
from controllers import timing


OBSERVERS = ("frozen", "ls", "gated", "kf")
DISTURBANCE_AWARE = ("gated", "kf")
REJECTION_REASONS = ("no_crossing", "reach_bound", "incoming_direction", "far_from_palm", "qp_infeasible",
                     "follow_through", "nonlinear_check", "endpoint_error", "speed_request", "fallback_used")


class DisturbanceAwareMPC(CatchingMPC):
    """CatchingMPC that predicts the ball with the observer's current g + a_w."""
    observer = None

    @property
    def ball_acceleration(self):
        estimate = None if self.observer is None else self.observer.estimate
        return None if estimate is None else estimate.gravity


def make_observer(name, gravity, seed, case, kf_min_frames):
    # Same noise stream for every variant of a throw (as in observed_long_arc.py).
    noise = np.random.SeedSequence([seed, case, 93])
    if name == "frozen":
        return FrozenObserver(gravity, noise)
    if name == "ls":
        return BallObserver(gravity, noise)
    if name == "gated":
        return WindGatedObserver(gravity, noise)
    if name == "kf":
        return DisturbanceObserver(gravity, noise, min_frames=kf_min_frames)
    raise ValueError(name)


class Recorder:
    """Logging only. Nothing here is read by the controller."""

    def __init__(self, observer, wind, center):
        self.observer, self.wind, self.center = observer, wind, center
        self.history = []          # (time, estimate) at each new estimate before contact
        self.last_free = None      # (time, true ball position) on the last pre-contact step
        self.touch = None
        self.closest = np.inf

    def __call__(self, model, data, info):
        now = float(data.time)
        estimate = self.observer.estimate
        if info["first_contact_s"] is None:
            ball = data.joint("flight").qpos[:3].copy()
            self.last_free = (now, ball)
            if estimate is not None and (not self.history or self.history[-1][1] is not estimate):
                self.history.append((now, estimate))
            palm = data.body("hand/palm_lower")
            hand = palm.xpos + palm.xmat.reshape(3, 3) @ np.array([0., -.055, -.08])
            self.closest = min(self.closest, float(np.linalg.norm(ball - hand)))
        elif self.touch is None:
            self.touch = self.last_free

    def forecast_error(self, horizon):
        """Error of the estimate available `horizon` seconds before touch, at touch time."""
        if self.touch is None:
            return None
        t_touch, ball = self.touch
        usable = [e for t, e in self.history if t <= t_touch - horizon + 1e-9]
        if not usable:
            return None
        predicted, _ = usable[-1].at(t_touch)
        return float(np.linalg.norm(predicted - ball))


# "original": closure starts at first contact (all archived wind results).
# "early_close": closure starts DEFAULT_LEAD (115 ms) before the predicted arrival
# (controllers/lead_closure.py, results/cushion).
HANDS = {"original": SphereCageClosure, "early_close": LeadClosure}


def run_trial(model, center, seed, case, start, velocity, duration, profile, name, kf_min_frames,
              fallback_tolerance=None, hand="original"):
    wind = wind_for(profile, seed, case, duration)
    observer = make_observer(name, model.opt.gravity, seed, case, kf_min_frames)
    recorder = Recorder(observer, wind, center)

    planners = []

    def planner(*args, **kwargs):
        mpc = DisturbanceAwareMPC(*args, fallback_tolerance=fallback_tolerance, **kwargs)
        mpc.observer = observer if name in DISTURBANCE_AWARE else None
        planners.append(mpc)
        return mpc

    row, calls, _ = run_case(model, start, velocity, case, "wind", seed, "mpc_match",
        tracker_factory=DiscreteArmFilter, hand_controller_factory=HANDS[hand],
        mpc_acceleration_limit=3., follow_through=FollowThrough(),
        approach=CatchApproach(fraction=.30), observer=observer,
        height_offsets=STRATEGIES["seven_heights"], frame_observer=WindForce(wind, recorder),
        planner_factory=planner)
    shift = wind.displacement(duration)
    last = recorder.history[-1][1] if recorder.history else None
    true_wind = wind.at(recorder.history[-1][0]) if recorder.history else None
    row.update(
        profile=profile, observer=name, hand=hand, case=case, fallback_tolerance_m=fallback_tolerance, home_crossing_s=duration,
        wind_onset_s=wind.onset, wind_length_s=min(wind.length, 9.),
        wind_ax=wind.acceleration[0], wind_ay=wind.acceleration[1],
        equivalent_wind_m_s=equivalent_wind_speed(wind.acceleration),
        wind_shift_at_nominal_mm=1000 * float(np.linalg.norm(shift)),
        closest_free_mm=1000 * recorder.closest,
        forecast100_at_touch_mm=None if recorder.forecast_error(.1) is None else 1000 * recorder.forecast_error(.1),
        forecast200_at_touch_mm=None if recorder.forecast_error(.2) is None else 1000 * recorder.forecast_error(.2),
        final_accel_error=None if last is None else float(np.linalg.norm(
            last.gravity - model.opt.gravity - true_wind)),
        wind_model_ticks=getattr(observer, "wind_ticks", getattr(observer, "gust_count", None)),
        infeasible_ticks=sum(r["feasible"] == 0 for r in calls),
        max_feasible=max((r["feasible"] for r in calls), default=0),
        median_qp_ms=float(np.median([r["cpu_ms"] for r in calls])) if calls else None,
        p95_qp_ms=float(np.percentile([r["cpu_ms"] for r in calls], 95)) if calls else None,
        cpu_over_budget=sum(r["cpu_ms"] > 20. for r in calls), timing=timing.mode())
    # Why candidates were rejected (diagnostic only; see CatchingMPC.solve).
    rejections = planners[0].rejections if planners else {}
    row.update({f"reject_{k}": rejections.get(k, 0) for k in REJECTION_REASONS})
    return row


def summarize(rows):
    summary = []
    for profile in PROFILES:
        for name in OBSERVERS:
            group = [r for r in rows if r["profile"] == profile and r["observer"] == name]
            if not group:
                continue
            n = len(group)
            entry = dict(profile=profile, observer=name, n=n)
            for outcome in ("contacted", "held", "qualified"):
                k = sum(int(r[outcome]) for r in group)
                low, high = wilson(k, n)
                entry.update({outcome: k, f"{outcome}_ci_low": low, f"{outcome}_ci_high": high})
            for column in ("forecast200_at_touch_mm", "closest_free_mm", "wind_shift_at_nominal_mm"):
                values = [r[column] for r in group if r[column] is not None]
                entry[f"median_{column}"] = float(np.median(values)) if values else None
            entry["throws_with_infeasible_ticks"] = sum(r["infeasible_ticks"] > 0 for r in group)
            entry["no_contact"] = sum(not int(r["contacted"]) for r in group)
            summary.append(entry)
    return summary


def paired(rows):
    out = []
    for profile in PROFILES:
        subset = [r for r in rows if r["profile"] == profile]
        for a, b in (("ls", "frozen"), ("gated", "ls"), ("kf", "ls"), ("gated", "kf")):
            for outcome in ("held", "qualified"):
                result = paired_comparison(subset, ("seed", "case"), a, b, outcome)
                if result["pairs"]:
                    out.append(dict(profile=profile, **result))
    return out


def uniform(rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    return [{k: r.get(k) for k in keys} for r in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[950, 951, 952])
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=list(DEFAULT_PROFILES))
    parser.add_argument("--observers", nargs="+", choices=OBSERVERS, default=list(OBSERVERS))
    parser.add_argument("--cases", type=int, nargs="+", help="subset of the 8 throws per seed")
    parser.add_argument("--kf-min-frames", type=int, default=8,
                        help="8 matches the LS first-estimate time (0.16 s) for a fair comparison")
    parser.add_argument("--fallback-tolerance", type=float, default=None,
                        help="best-effort MPC: when no intercept meets the 5 mm terminal bound, move the "
                             "palm as close as possible within this distance (m); off by default")
    parser.add_argument("--hand", choices=tuple(HANDS), default="original",
                        help="finger closure: at first contact (original) or 115 ms before predicted arrival")
    parser.add_argument("--timing", choices=timing.MODES, default="measured",
                        help="fixed: deadlines never missed, so paired results do not depend on CPU load; "
                             "measured CPU time is still reported (median_qp_ms, p95_qp_ms, cpu_over_budget)")
    parser.add_argument("--smoke", action="store_true", help="one seed, two throws, steady wind only")
    args = parser.parse_args()
    timing.set_mode(args.timing)
    if args.smoke:
        args.seeds, args.cases, args.profiles = [950], [0, 1], ["steady"]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    model = build_scene("ball")
    center = capture_center(initial(model))
    rows = []
    for seed in args.seeds:
        for case, start, velocity, duration, _, _ in throws(center, model.opt.gravity, seed):
            if args.cases is not None and case not in args.cases:
                continue
            for profile in args.profiles:
                # Rotate the run order so no observer is always first.
                k = case % len(args.observers)
                for name in args.observers[k:] + args.observers[:k]:
                    row = run_trial(model, center, seed, case, start, velocity, duration,
                                    profile, name, args.kf_min_frames, args.fallback_tolerance, args.hand)
                    rows.append(row)
                    print(seed, case, profile, name, "held", row["held"], "qualified", row["qualified"],
                          "f200 mm", None if row["forecast200_at_touch_mm"] is None
                          else round(row["forecast200_at_touch_mm"], 1), flush=True)
    write_rows(args.output_dir / "trials.csv", uniform(rows))
    summary = summarize(rows)
    write_rows(args.output_dir / "summary.csv", summary)
    pairs = paired(rows)
    if pairs:
        write_rows(args.output_dir / "paired.csv", pairs)
    for entry in summary:
        print(f'{entry["profile"]:7s} {entry["observer"]:7s} held {entry["held"]}/{entry["n"]} '
              f'qualified {entry["qualified"]}/{entry["n"]} '
              f'f200 {entry["median_forecast200_at_touch_mm"]}')


if __name__ == "__main__":
    main()
