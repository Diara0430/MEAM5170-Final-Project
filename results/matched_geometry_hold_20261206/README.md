# First-contact-matched geometry support — 2026-12-06

This experiment compares the existing `GeometrySupportGrasp` with the original hand controller on the root cuboid experiment path. The assist uses previous-step simulated contacts, a weighted contact normal and fingertip positions to choose an unloaded finger and apply a small, temporary closing bias. Its inherited nominal support detector uses MuJoCo's true object center, and all contact signals are simulated. It is not tactile-only, hardware-validated, force-closure proof, or an ML controller. The extra actuator-command torque-equivalent is clipped to 0.20 N m; this is not a bound on actual contact force.

Eight accepted, contacted captures use seeds 21041, 21042, 21044, 21045 and cases 0/1, normal profile, with measured timing. Four branches (original, original repeat, geometry shadow, geometry active) are run for every capture: 32 branches. Recorded planner decisions and arm/hand actuator commands are replayed until first contact. At first contact, qpos, qvel, act and ctrl match each capture to 1e-9 (all recorded differences 0). This does not match all solver or Python controller internal state. Post-contact arm and thumb deadlines remain measured, and detailed instrumentation itself adds computation. Policies are rotated in run order. The seeds were examined in prior work and are not a blinded held-out sample.

| Branch | Held / 8 | Qualified / 8 | Captures with extra command |
| --- | ---: | ---: | ---: |
| Original | 8 | 6 | 0 |
| Original repeat | 8 | 6 | 0 |
| Geometry shadow | 8 | 6 | 0 |
| Geometry active | 8 | 6 | 4 |

Because every baseline was held, this sample has no baseline holding failures and cannot evaluate rescue capability. There were no held or qualified gains or losses. In the four active-command conditions, paired final maximum drift differences ranged from −0.221 mm to +0.120 mm. The median was +0.024 mm; the median change of the 0.3–1.3 s force-weighted contact tangential speed was +0.050 mm/s. These tiny, mixed differences in four selected cases do not establish a benefit. Median peak arm acceleration change was 0; the two cases not qualified by either policy (21042/0 and 21045/0) had peaks of 8.55 and 6.36 rad/s² at first contact. This hand action starts after the earliest impact and is not an impact-reduction intervention. Forces and speeds are simulation diagnostics, not calibrated hardware measurements.

Each active branch recorded geometry selection, delivered steps and max extra torque-equivalent; shadow delivered zero additional command in every case. Four active cases delivered no additional command. All 32 trajectories passed strict held-score reconstruction and 2 ms contact/frame alignment checks. Real arm deadline misses were recorded as zero in these particular branches, but this is not a real-time guarantee. The full 2.3 s digit, tangential and joint traces are retained per branch; `analysis/pairs.csv`, `analysis/windows.csv` and `analysis/geometry_comparison.png` provide paired outcomes, contact motion and an English figure.

## Targeted repeat and gate probe

Three additional new captures of 21042/0 each had held=1, qualified=0, with no assist command. This does not reproduce the earlier drift failure and cannot show whether geometry assist would rescue that failed state. A fourth new capture used `--audit-gate`, adding read-only reason counters and corresponding overhead; original, repeat, shadow and active all held but were unqualified, and active delivered no command. In the 20–240 ms command window, the active gate's mutually exclusive *priority* labels counted 33 steps as ambiguous normal and 77 as already opposed, with zero selected steps (2 ms per step). Reasons can overlap before prioritization, and the rule's opposed-normal test is a simulated geometric proxy; neither proves a stable grasp. The selected prior failed trajectory was not replayed here.

## Reproduce

From the repository root with single-thread BLAS, run `python -B -m experiments.matched_geometry_hold --seeds 21041 21042 21044 21045 --cases 0 1 --timing measured --output-dir <new-directory>` and `python -B -m experiments.analyze_matched_geometry_hold --input-dir <new-directory> --output-dir <new-directory>/analysis`. Add `--audit-gate` to record priority gate reasons; this adds compute. `plot_geometry.py` recreates the main English figure. Existing geometry, matched-contact and hold-analysis tests passed (5 tests); separate malformed-input checks verified rejection of missing branches and a shadow extra-command record. No default controller or score was changed, and no machine learning was used.
