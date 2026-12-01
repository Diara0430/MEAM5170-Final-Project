"""Wind-disturbance ball catching with the best calm-air ball pipeline.

``wind_catch.py`` uses the older ``observed_long_arc`` configuration (``DiscreteArmFilter``,
contact-triggered closure). Its catches never pass the full criteria because the first-contact
joint acceleration is far above 4 rad/s^2. The calm-air rolling study
(``results/rolling_success``) solved most of that with ``track_reserve_edge``: deadline arm
filter with contact preview, rolling intercept updates, speed reserve and a recovery aim.

This script runs that pipeline (``rolling_reach.compare``) on the same throws and the same wind
realisations as ``wind_catch.py`` (``wind_for(profile, seed, case, duration)``), with the wind
applied as an external force on the ball through ``WindForce``. The controller does not see the
wind directly; it only receives the delayed, noisy camera track. ``--hand`` picks the finger
closure (contact-triggered, or ``LeadClosure`` 115 ms before the predicted arrival).
``--observers wind`` replaces the gravity-only track with ``controllers/wind_track.WindTrack``
(gated constant-wind estimate) and lets the MPC predict the ball with g + a_w.
``--fallback-tolerance`` enables the MPC's best-effort fallback (``wind_track.best_effort``).
No learning is used.
"""
import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
from pathlib import Path

from controllers import timing
from controllers.lead_closure import LeadClosure
from controllers.sphere_cage import SphereCageClosure
from controllers.wind_track import WindAwarePlanner, WindTrack, best_effort
from experiments.rolling_success import StudyTrack
from experiments.follow_through_ablation import save_csv
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from experiments.rolling_reach import compare
from experiments.wind_profiles import WindForce, equivalent_wind_speed, wind_for
from scene_setup.scene import build_scene

HANDS = {"original": SphereCageClosure, "early_close": LeadClosure}
CORE = "track_reserve"          # with recovery=True this is results/rolling_success's track_reserve_edge


OBSERVERS = {"track": (StudyTrack, None), "wind": (WindTrack, WindAwarePlanner)}


def run(model, seed, case, start, velocity, duration, profile, hand, camera="normal", observer="track",
        fallback_tolerance=None, *, hand_factory=None, contact_detection_delay=0., post_contact_object="truth",
        record_frame=None):
    wind = wind_for(profile, seed, case, duration)
    push = WindForce(wind)
    sensors = []
    mixin = OBSERVERS[observer][1]
    if fallback_tolerance is not None:
        mixin = best_effort(mixin, fallback_tolerance)

    def sensor(*args, **kwargs):
        sensors.append(OBSERVERS[observer][0](*args, **kwargs))
        return sensors[-1]

    row = compare(model, seed, case, start, velocity, camera, CORE, True,
                  record_frame=lambda m, d, info, *rest: (push(m, d, info),
                                                          record_frame and record_frame(m, d, info, *rest)),
                  trial_options=dict(hand_controller_factory=hand_factory or HANDS[hand],
                                     contact_detection_delay=contact_detection_delay,
                                     post_contact_object=post_contact_object),
                  sensor_type=sensor, planner_mixin=mixin)
    row.update(wind_profile=profile, hand=hand, observer=observer, camera=camera, case=case,
               fallback_tolerance_m=fallback_tolerance,
               wind_ticks=getattr(sensors[-1], "wind_ticks", None),
               equivalent_wind_m_s=equivalent_wind_speed(wind.acceleration),
               wind_onset_s=wind.onset, timing=timing.mode())
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--profiles", nargs="+", default=["calm", "steady", "gust"])
    parser.add_argument("--hands", nargs="+", choices=tuple(HANDS), default=list(HANDS))
    parser.add_argument("--observers", nargs="+", choices=tuple(OBSERVERS), default=["track"])
    parser.add_argument("--fallback-tolerance", type=float, default=None,
                        help="best-effort MPC fallback distance (m); 0.08 as in wind_catch")
    parser.add_argument("--camera", choices=("normal", "noisy"), default="normal")
    parser.add_argument("--cases", type=int, nargs="+")
    parser.add_argument("--timing", choices=timing.MODES, default="fixed")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    timing.set_mode(args.timing)
    model = build_scene("ball")
    center = capture_center(initial(model))
    rows = []
    for seed in args.seeds:
        for case, start, velocity, duration, *_ in throws(center, model.opt.gravity, seed):
            if args.cases is not None and case not in args.cases:
                continue
            for profile in args.profiles:
                for hand in args.hands:
                    for observer in args.observers:
                        row = run(model, seed, case, start, velocity, duration, profile, hand, args.camera,
                                  observer, args.fallback_tolerance)
                        rows.append(row)
                        print(seed, case, profile, hand, observer, "held", row["held"], "qualified",
                              row["qualified"], "peak_accel", round(float(row["peak_accel"]), 1), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_csv(args.output, rows)


if __name__ == "__main__":
    main()
