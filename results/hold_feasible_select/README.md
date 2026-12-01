# Gravity-scored and kinematically feasible post-catch orientation

## Method

At 400, 600 and 800 ms after first contact, the experiment records the current simulated contacts, palm pose and object-to-palm velocity. When the existing shadow-study gate permits evaluation, nine candidate palm orientations are scored with the static half-friction gravity-wrench LP. Starting with the highest score, candidates that exceed one object weight and improve the current orientation by 0.15 weight are tested for IK, joint limits, reference speed <= 1 rad/s, reference acceleration <= 4 rad/s² and 41-point sampled self/floor collision. Durations of 0.8, 1.2 and 1.6 s are tried in that order. If no candidate passes, the experiment waits until the next sampled time. It does not reduce or clip the measured initial acceleration to make the trajectory pass.

Once a candidate is found, three branches start from the same copied state: a keep-pose stopping reference, a fixed +10° palm-y target, and the selected target. All use the selected candidate's duration and the existing arm reference tracker. Finger actuator commands are frozen at the snapshot. Each branch runs for the chosen duration plus 0.4 s, which can be 1.2, 1.6 or 2.0 s. The LP calculation happens after the full original catch, and selects only from the captured snapshot: the later catch outcome is recorded for analysis but not used by selection. Its computational latency is not included in the branch. This is an offline, oracle-contact pilot and not a real-time closed-loop controller.

The goal fixes the palm body origin while changing its rotation. The keep-pose branch still commands a stopping trajectory from the measured joint velocity and acceleration, so it is not a frozen-command baseline. The MuJoCo copy is forwarded before planning, which can change solver internals. The existing IK allows up to 2 mm and 2° error. Collision checks sample 41 reference states and exclude contacts with the object; they do not certify collision-free motion or actuator torque feasibility. Actual tracking, contacts and object motion can differ from the reference. The recorded acceleration and speed cover the post-capture branch, not the earlier impact.

## Results

Seed 2311 and 2312, cases 0/1/4/7, normal observations, box and rock. There are 16 shape-launch conditions; shapes share launch seeds and are not independent datasets. All original runs met the existing held criterion. A score-improving candidate passing reference checks was found in all 16 conditions, at the first or a later eligible snapshot.

| Comparison | Seed 2311 | Seed 2312 |
| --- | ---: | ---: |
| Conditions | 8 | 8 |
| Selected branches passing reference checks | 8 | 8 |
| Matched keep-pose branch also passing checks | 8 | 7 |
| Selected peak object displacement higher / lower than keep-pose | 8 / 0 | 5 / 2 |
| Median selected minus keep-pose maximum displacement | +0.375 mm | +0.300 mm |

In 2312/box/7 the selected branch passed but the keep-pose stopping reference violated a joint bound, so that condition has no valid matched drift comparison. Across the 15 valid comparisons, the selected motion increased the maximum displacement in 13 and reduced it in 2. No selected branch touched the floor or recorded a raw finger-contact gap in its branch window. These are already-held objects, so the experiment does not measure recovery of failed catches. Peak displacement is measured from the object-palm pose at branch start, not from the original catch's scoring reference.

For 2311/box/7 all tested trajectories at 400 and 600 ms failed the reference acceleration check. At 800 ms a +10° palm-x candidate passed; waiting changed the captured state and is not evidence that the rejected trajectories became safe in the original state. Other candidates were rejected for IK and reference speed. All decisions and rejected candidates are in `candidates.csv`; `samples.csv` retains readiness at each captured instant and `branches.csv` includes the two control branches. The original held outcome is not part of the online eligibility gate.

The result does not support promoting the static-score rotation: the score typically rises while measured object displacement also rises. A stronger next test requires continuing the actual arm and finger feedback controllers and testing failed or slipping catches, rather than only already-held states. Contact force and friction information here come directly from the simulator. No machine learning is used.

## Reproduce

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python -B -m experiments.hold_feasible_select --seed 2311 --output-dir runs/hold_feasible_2311
python -B -m experiments.hold_feasible_select --seed 2312 --output-dir runs/hold_feasible_2312
```

Fixed deadline timing assumes all computation meets the deadline. The selection was computed after the original run and its CPU time was not measured or charged. Experiments use the current local working tree, which includes uncommitted changes outside this pilot.
