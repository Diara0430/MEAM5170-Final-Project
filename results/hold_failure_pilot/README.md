# Post-catch tilt on previously failed catches

## Design

The development conditions were selected from the existing fixed-timing irregular-object study, choosing box cases that had failed the project's held criterion, and the corresponding rock cases for the same seeds and launch indices. Seeds 1304, 1305, 1306 and 1309 each use two selected cases, box and rock: 16 shape-launch conditions, with launch parameters paired across shapes. These conditions were chosen using their prior outcomes and are not a held-out estimate of general performance.

For each condition, shadow, active, and shadow-repeat runs execute the full catching loop. The post-catch candidate uses simulator contact state and the existing gravity-wrench ranking, inverse kinematics, and reference trajectory checks. The hand feedback controller remains live. Shadow performs the candidate calculation without using the resulting arm reference. Fixed deadline timing assumes computations meet the controller deadline, and this evaluation does not measure selection runtime. The inertial and collision limitations in `results/hold_live_pilot` apply. Shapes spin at 2, 5, or 10 rad/s using the same launch setup as `results/irregular_catch/trials_fixed.csv`.

The prior and rerun shadow match exactly in held outcome and recorded maximum drift for all 16 conditions. Shadow and shadow-repeat also match on acceptance, first-contact time, held/qualified scores, drift, speed, acceleration, margin, force fraction, selection time and angle. Active and shadow share launch and first-contact times, but full simulator and Python controller states at intervention were not copied or proven identical. No machine learning was used.

## Outcomes

| Outcome | Shadow | Active |
| --- | ---: | ---: |
| Held | 8/16 | 9/16 |
| Held gains / losses compared with shadow | — | 1 / 0 |
| Conditions receiving a tilt | — | 15/16 |

All seven box conditions that failed the shadow held criterion remained failed under active. One fast failure never met the candidate gate by the available sampled times and received no action. The one held gain was rock, seed 1306 case 6. This single gain and the sample selection do not establish an improvement in general catching performance.

There was one loss of the project's strict full qualification: seed 1305 rock case 0 was held in both branches, but the active branch had a joint margin of approximately −3.49e−10 rad, while shadow remained positive. This is a very small numerical boundary violation, not evidence of a large physical joint excursion. It still fails the existing strict threshold. All 48 trials are retained, including conditions with no action.

## Focused rerun of the held gain

The original shadow and active results were independently rerun with a per-step contact-force and object-position observer. All recorded output metrics matched the corresponding pilot trial. The observer logged identical digit status, palm-frame position, drift, and per-group normal loads in shadow and active through the 802 ms post-step sample. This verifies these measured quantities, but not the complete internal state, prior to active control taking effect.

The selected palm rotation was −10° about the palm y axis at the 800 ms step-start snapshot. Shadow had four consecutive raw no-finger-contact steps at post-step 1056–1062 ms (8 ms total) and another isolated step at 1162 ms. Active had no raw finger-contact gap after the hold scoring start. Neither branch contacted the floor or exceeded the 25 mm drift threshold. Both had a maximum palm-relative center displacement of 5.912 mm. During the shadow's five no-finger-contact steps, the palm carried approximately 0.56–0.58 N of normal load.

Thus the changed held label is explained by the project's strict continuous-finger-contact condition. The traces do not show an object dropping to the floor in the shadow run, and do not prove a general anti-slip or recovery effect. The detailed signals are simulated solver measurements, not calibrated tactile sensors. Trace files use post-step times; the selection timestamp is step-start, offset by one 2 ms step.

## Remaining experiments

1. Measure full simulator and controller state at the intervention and compare same-state continuation with original arm and hand feedback, a fixed tilt and the scored tilt.
2. Add multiple failure and near-failure conditions, including cases that have not already failed before selection; separately report floor contact, fingertip gaps, displacement, rotation, friction and torque.
3. Test new held-out seeds, shapes, masses, friction, winds, and sensor latency; report gated-out and unplanned runs.
4. Charge LP/IK computation and command delivery to measured deadlines, model imperfect tactile sensing, and verify real joint/actuator limits.
5. Compare a bounded finger-force or contact-support action against turning the whole hand, and investigate contact forces throughout any intervention.
6. Select a controller only after paired validation; then prepare English figures, replay and course report.

## Reproduce

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python -B -m experiments.hold_failure_pilot --seed 1306 --cases 2 6 --output-dir runs/failure1306
python -B -m experiments.hold_failure_trace --seed 1306 --shapes rock --cases 6 --output-dir runs/failure_trace1306
```

The pilot reads the current working tree, including existing uncommitted changes to the catch and controller code.
