# Matched cuboid trials: proximal angle and closure speed

## Setup

This study tests near-palm LEAP joints 1, 5 and 9. The existing baseline uses `ProximalCushionClosure` at 100% target. The new isolated experimental controller has the same baseline command when multiplier is 1; a no-op reference hook was added to the standard joint-aware controller, and tests check that multiplier 1 agrees with the prior controller on an identical state.

| Variant | Target scale for joints 1, 5, 9 | Reference duration |
| --- | ---: | ---: |
| Control and control repeat | 100% | Original |
| Angle 85% | 85% | Original |
| Duration 150% | 100% | 1.5× |
| Duration 200% | 100% | 2× |

For joints 5 and 9 the baseline smooth reference is 0.14 s; the independent index trajectory is 0.29 s. The duration variants scale these to 0.21/0.435 s and 0.28/0.58 s respectively. Other shape references retain their baseline timing, and their dynamics can nevertheless change through coupling. Index trajectory uses its own existing torque tracker. Reference durations are not hard limits on measured joint speeds; target scaling is not a hard bound on physical angle.

For each launch, capture one real-deadline planning run and replay its stored planner outputs, timeout decisions and actuator commands through the first contact. Each branch verifies post-step first-contact `qpos`, `qvel`, `act` and `ctrl` against capture at tolerance 1e-9. All 80 replay checks had zero recorded difference. This does not compare every MuJoCo solver-internal variable or Python controller state. After first contact, feedback, arm deadlines, and thumb-planner deadlines run normally and can differ; order rotates by seed/case/profile. Two control replays per capture provide a limited repeatability check, not a substitute for freezing all post-contact timing.

The first set uses seeds 1701 and 1702; the second uses seeds 1801 and 1802. Each includes cases 0 and 3 and normal/noisy observations: eight launch/profile captures per set. These profiles share physical throws, and these case families and seeds have appeared in earlier diagnostics, so the second set uses new seeds relative to the first set, not an entirely untouched benchmark. All 16 captures had an accepted plan and reached contact; no ineligible captures were omitted in this run. Counts are conditional on accepted/contacted captures and are not overall catch rates.

## Matched results

| Variant | First set held / 8 | Second set held / 8 | Gains vs. control (first / second) | Losses vs. control (first / second) |
| --- | ---: | ---: | ---: | ---: |
| Control | 5 | 6 | — | — |
| Control repeat | 5 | 6 | 0 / 0 | 0 / 0 |
| Angle 85% | 4 | 7 | 0 / 1 | 1 / 0 |
| Duration 150% | 4 | 6 | 0 / 0 | 1 / 0 |
| Duration 200% | 4 | 6 | 0 / 0 | 1 / 0 |

The repeated controls had the same hold outcomes per capture in both sets; one first-set control and one second-set duration-200 replay recorded arm deadline misses, so this is not full equality of timing. `held` is the project's finite-horizon hold criterion, and `qualified` is stricter. In the second set, angle 85% rescued one control that lost finger contact without recorded floor contact. In the first set, all three changes lost a control that had held. Duration 200% also turned one non-held/no-floor control into a floor event in the second set, even though total held count was unchanged. These are small-sample observations, not evidence for globally better or worse performance.

The median paired change in measured peak proximal speed for duration 200% was -3.35 rad/s in the first set and -2.97 rad/s in the second. Median change in the 80–200 ms outward-speed proxy was -0.0226 and -0.0060 m/s respectively. Angle 85% reduced measured peak speed by about 1.08 and 1.04 rad/s in the two sets. These are measured response summaries; gains and losses show that slowing or reducing the target does not reliably preserve support. The force values and friction ratios in the CSV are simulation diagnostics, not calibrated real-world measurements, and no change proves improved friction or hardware safety.

No default parameter is changed or recommended based on these results. The next candidate is a contact-aware policy that slows an already loaded finger only temporarily while preserving the ability to close and maintain opposing support. It needs a controlled matched comparison, multiple first-contact states, baseline-repeat checks and post-contact timing audit before deployment.

## Reproduce

```powershell
cd 'C:\Users\gaoqi\Documents\GitHub\MEAM5170-Final-Project'
$env:OPENBLAS_NUM_THREADS='1'
& 'D:\test code\.venv\Scripts\python.exe' -B -m experiments.matched_proximal_speed --seeds 1701 1702 --cases 0 3 --profiles normal noisy --output-dir results/my_proximal_speed
& 'D:\test code\.venv\Scripts\python.exe' -B -m experiments.analyze_proximal_speed --input results/my_proximal_speed/trials.csv --output-dir results/my_proximal_speed/analysis
```

Contact CSVs sample every 10 ms plus all relevant contact-state changes; `trials.csv` contains all captures and branches. No viewer, video, or machine learning is used.
