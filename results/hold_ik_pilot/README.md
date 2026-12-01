# Post-catch palm-orientation IK pilot

This pilot follows the static shadow experiment in `results/hold_tilt_shadow`. It captures a copied MuJoCo state at 600 ms after first contact, then branches to an unchanged palm orientation, a fixed +10° rotation about the palm y axis, and the candidate selected by the existing gravity-wrench score. The score uses the contact snapshot and assumes fixed relative contacts, a 3 N group force cap and half nominal friction for selection. It runs offline, and no learned method is used.

The target keeps the palm body origin fixed while changing orientation. Existing damped-least-squares IK and a 0.8 s quintic arm reference check joint limits, reference speed and acceleration, plus 41-point sampled self/floor collision. The reference starts with the captured joint velocity and acceleration and ends at rest. All branches use `ArmReferenceTracker`, while the hand actuator commands remain fixed at snapshot values. Each resulting trajectory is simulated for 1.2 s. This is an isolated post-capture test, not continuation of the complete original arm/hand control loop. The hold branch also constructs a stopping reference with the initial palm pose; it does not hold actuator commands exactly constant. A MuJoCo forward update after copying can change solver internals, so exact continuation equivalence is not claimed.

All four simulated releases used seed 2311, box, normal observations and fixed deadline timing. All four complete original catch runs met the existing held criterion. Each attempted branch records IK error, reference limits, collision check, actual peak seven-axis speed/acceleration, actuator target clipping, object-palm displacement, raw finger-contact gaps, floor contact and final orientation error. Reference checks do not guarantee actual limits, all path collisions, torque feasibility, or real hardware safety. The test uses simulated contact positions and forces.

| Case | Keep-pose drift | Fixed +10° y drift | Selected candidate and result |
| --- | ---: | ---: | --- |
| 0 | 9.94 mm | 10.05 mm | −10° y, 10.31 mm |
| 1 | 4.93 mm | 5.64 mm | −10° y, 5.33 mm |
| 4 | 1.82 mm | 2.99 mm | −10° y, reference speed exceeded 1 rad/s |
| 7 | Reference acceleration exceeded 4 rad/s² | Same initial acceleration violation | −10° x, same initial acceleration violation |

No executed branch touched the floor or had a recorded raw finger-contact gap during the 1.2 s branch. The two executed selected motions produced higher peak displacement than the keep-pose stopping references; this is a small pilot with no evidence of improved retention. In case 7 the acceleration threshold is already exceeded at the beginning of the generated reference, including the keep-pose branch, so a more careful transition or a later selection time is needed. A zero-angle candidate should not be assumed safe without checking initial conditions.

The candidate generation only tests the highest-scoring tilt. It does not yet rerank the remaining candidates if the highest-scoring one is infeasible, include uncertainty or changing contact states in the trajectory optimization, or update finger forces. A next experiment should select among candidates after IK/trajectory checks, use an arm reference transition that respects the current acceleration, and run paired dynamic tests with the live arm and hand controllers. These pilot numbers do not establish that the LP score predicts an improvement in dynamic grasping.

## Reproduce

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python -B -m experiments.hold_ik_pilot --shape box --output-dir runs/hold_ik_pilot
```

The experiment reads the current local code. Fixed timing assumes no missed computational deadlines and is not a real-time validation.
