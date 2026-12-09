# Matched proximal-angle and timing audit — 2026-12-05

This extends the existing `matched_proximal_speed` study using four seeds (21041, 21042, 21044, 21045), two throw cases (0 and 1), and the normal observation profile: eight capture conditions. Eight captures and 40 replay branches completed. All captures reached contact with an accepted plan, and every replay matched the capture's first-contact `qpos`, `qvel`, `act`, and `ctrl` to within 1e-9 (recorded maximum difference 0). This check does not include all solver internals or controller state. The captured planner decisions, overrun schedule and actuator commands are replayed through the first contact; subsequent feedback and real-time deadline decisions remain live. Two control replays per capture check limited repeatability.

This is the root experiment path and is not the pinned presentation launcher; the fixtures use recent seed/case identifiers but the output is a new experiment, not a replay of the earlier presentation trace. These seeds were examined in earlier diagnostics, not selected as an untouched holdout. Results are conditional on eligible accepted/contacted captures and cannot be interpreted as general catch probabilities.

| Variant | Finger target | Reference duration | Held / 8 | Qualified / 8 | Gains / losses vs control |
| --- | --- | --- | ---: | ---: | --- |
| Control | 100% | 1.0× | 6 | 2 | — |
| Control repeat | 100% | 1.0× | 7 | 3 | 1 / 0 |
| Angle 85% | 85% | 1.0× | 4 | 3 | 0 / 2 |
| Duration 150% | 100% | 1.5× | 6 | 0 | 0 / 0 |
| Duration 200% | 100% | 2.0× | 6 | 3 | 1 / 1 |

The angle experiment changes target endpoints for hand joints 1, 5 and 9; it is not a guaranteed 15% reduction of measured physical angle. The duration experiments change the reference timing for these joints (baseline middle/ring 0.14 s; index 0.29 s), not a hard joint-speed limit. Physical speed is affected by contacts and actuator dynamics. Over the first 200 ms after contact, median paired changes in the maximum measured proximal joint speed versus control were approximately −0.60, −1.59 and −3.33 rad/s for angle 85%, duration 150% and duration 200%, respectively. The 200% duration's median paired change in the 80–200 ms outward relative-speed proxy was −0.042 m/s; this is not a guarantee of lower rebound in every case.

One capture (21044/0) had inconsistent held and qualified results between the two otherwise identical control replays. Its post-contact outcome is timing-sensitive; duration-200's apparent gain on that same capture must not be attributed to the duration change. Among the seven captures whose two control hold outcomes agreed, control held 6/7, angle-85 held 4/7, duration-150 held 6/7, and duration-200 held 5/7. The small sample and unconstrained post-contact timing prevent a robust causal or generalization claim. None of these variants is promoted to the default controller based on this audit.

Contact traces record sampled digit normal loads, friction ratios and contact-state changes. This audit does not measure tangential contact-relative velocity and does not directly establish a sliding mechanism; force is simulated. Deadline misses occur after contact as well, and totals alone do not identify why the repeated controls differed.

## Reproduce

With the repository root on `PYTHONPATH`, run `experiments.matched_proximal_speed` with `--seeds 21041 21042 21044 21045 --cases 0 1 --profiles normal --output-dir <new-directory>`, followed by `experiments.analyze_proximal_speed --input <new-directory>/trials.csv --output-dir <new-directory>/analysis`. Run serially to avoid added contention. The experiment runs real wall-clock deadlines after contact, so exact results may change across runs. The `analysis` directory contains per-capture, per-variant and aggregate CSVs and an English figure. Existing `experiments.test_proximal_speed` passed before running.
