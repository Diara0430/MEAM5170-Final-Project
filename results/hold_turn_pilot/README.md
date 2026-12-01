# Post-catch joint-6 rotation pilot

This exploratory test branches from copied MuJoCo data at 600 ms after first contact. Each branch begins from the same copied simulator data and current actuator commands. The same captured state is used for 0°, −10° and +10° joint-6 target changes. Joint 6 uses a 0.8 s quintic position setpoint followed by 0.4 s of holding. All other arm and hand actuator commands are held at their snapshot values. The object is not reset.

This isolated maneuver is not the complete closed-loop catching controller. The other arm commands and finger setpoints remain frozen. The branch performs a forward computation after copying, so it cannot claim identical live solver caches or prove equivalence to continued closed-loop execution. It is an exploratory physical comparison, not a replay of the exact original 2 s held scoring. Joint 6 rotation is not a palm-coordinate ±10° rotation and does not execute the candidate picked by the preceding static LP. The initial joint target is checked against the model actuator and joint bounds; no full-path collision or all-joint torque safety certification is performed.

## Results

Seed 2311, normal observation, long cuboid cases 0, 1, 4 and 7. Each capture was originally held by the full simulated catch. Maximum object-center drift is relative to the palm at the branch start, measured across 1.2 s.

| Case | 0° drift | +10° drift | −10° target |
| --- | ---: | ---: | --- |
| 0 | 9.96 mm | 10.40 mm | Outside permitted range |
| 1 | 4.91 mm | 9.05 mm | Outside permitted range |
| 4 | 0.45 mm | 2.93 mm | Outside permitted range |
| 7 | 4.55 mm | 4.29 mm | Outside permitted range |

No branch contacted the floor or lost raw finger contact during this window. The +10° branches reached approximately 10.0° physical joint displacement. Their maximum seven-axis speed was about 0.370 rad/s, and maximum seven-axis acceleration was 1.30–1.39 rad/s². These extrema are measured only in the branched 1.2 s maneuver, not across the preceding catch, and do not certify the remaining constraints. In three cases the +10° motion increased drift. This sample is too small to determine general effectiveness.

The prototype initially set the joint target to its current physical angle, causing a control discontinuity. The reported experiment starts from the already-applied actuator target instead. This removed that artificial initial peak. The final method still does not regulate contact forces or test the LP-selected palm direction.

Next, compute feasible wrist/arm inverse kinematics for the LP-selected palm-axis motion, verify path and actuator limits, use the actual closed-loop arm and hand controllers, and compare the same captured state against no rotation and fixed-angle controls on new shapes and throws. No machine learning was used.

## Reproduce

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python -B -m experiments.hold_turn_pilot --shape box --output-dir runs/hold_turn_pilot
```

Fixed deadline timing is used, which models successful deadlines and is not real-time validation. Results depend on the current source and may differ when existing local changes affect the upstream catch.
