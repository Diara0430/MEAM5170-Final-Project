# Instrumented cuboid timelines — 2026-12-05

These are new instrumented reruns of three fixtures from the expanded audit, not exact replays of the archived runs. Each uses the presentation shape/box/pose/normal path. Recording is passive with respect to commands and physics state, but adds computation and can affect the wall-clock timing and deadline decisions. All plots are in English; each CSV records one sample per simulation frame. The optional recorder added to the presentation runner can generate further timelines.

| Seed / case | Held | Qualified | Max drift (mm) | First >25 mm (s after contact) | Peak arm acceleration (rad/s²) | Peak time (s from contact) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 21041 / 0 | 1 | 1 | 6.28 | — | 3.78 | −0.270 |
| 21042 / 0 | 0 | 0 | 28.93 | 1.850 | 3.79 | −0.212 |
| 21045 / 1 | 1 | 1 | 20.63 | — | 3.80 | −0.506 |

The failed 21042/0 rerun maintained finger contact after the 300 ms settling window, and no floor contact was recorded before the simulation ended. Its recorded maximum displacement crossed 25 mm at +1.850 s, explaining its held=0 score under the existing scoring rule. This is gradual relative displacement, not proof of a particular sliding mechanism. The object rotated roughly 74 degrees relative to the palm within 300 ms after first contact, then continued to translate; rotation is measured from the first recorded contact pose.

The earlier expanded audit had one held-but-unqualified 21045/1 trial with 11.35 rad/s² peak acceleration. The present rerun did not reproduce the exceedance. All three recorded peak accelerations occurred before initial contact; that observation does not locate or explain the earlier 11.35 rad/s² peak. Frame-derived peak acceleration matched each rerun's reported scoring peak to within 1e-5 rad/s².

The recorded `drift_mm` is a running maximum using a reference initialized 300 ms after contact; its initial zeros do not mean the object was motionless. Normal and tangential plots sum nonnegative contact-force magnitudes over hand-object contacts and are MuJoCo simulation values, not calibrated measured hand forces. The friction ratio is the maximum per loaded contact of |Ft|/(mu Fn) where Fn >= 0.1 N. A value near one is not sufficient by itself to prove sliding: contact identity can change, contact velocity was not recorded, and solver/contact geometry affects these diagnostics. No real-world friction guarantee follows.

Timeline tracing is diagnostic only: the pose controller, dynamic model and score thresholds were not changed. The traces do not reproduce prior solver schedules and are not paired causal experiments. For an additional run use `python run.py shape --object box --seed 21042 --cases 0 --trace-dir <new-dir> --output <result.json>` from `presentation/code`; do not reuse an existing seed/case trace path. Run `plot_timelines.py` here to recreate the three figures.
