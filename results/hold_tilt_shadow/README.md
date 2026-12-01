# Post-catch wrist tilt shadow experiment

The existing `support` planner and original hand closure caught 24 of 32 simulated throws. The shadow scorer found a candidate with higher static gravity capacity in 22 of the 29 runs that had an eligible snapshot. Twenty of those 22 runs already held the object with the original controller. At the first eligible snapshot, no candidate changed a gravity-infeasible grasp into a gravity-feasible grasp. This is evidence about a static score, with active wrist motion still untested.

## Method

The experiment uses the committed controller at `9a79045`. Seed 2311, cases 0, 1, 4 and 7, cover box, cylinder, ellipsoid and rock under both normal and noisy observations. Profiles and shapes reuse the launch recipe. Each condition was run twice, once without the recorder and once with it. All 32 pairs matched exactly on the recorded first-contact time, acceptance, held and qualified scores, displacement, peak arm speed and acceleration, joint margin and force fraction. Deadline decisions use fixed timing for reproducibility.

The recorder samples completed-step contact forces and the corresponding step-start kinematics and generalized velocities at 400, 600 and 800 ms after first contact. It includes points carrying at least 0.02 N on the hand. A snapshot is eligible after plan acceptance when at least two hand groups are loaded and the simulated object-to-palm relative speed at the object center of mass is at most 0.05 m/s with relative angular speed at most 1 rad/s. These are exploratory thresholds. Failed or ineligible runs remain in the trial count. The optimizer runs after each simulation.

Each candidate is a rigid rotation of the hand, object and contact set by 0, ±5 or ±10 degrees about one of the two palm tangent axes. In the frozen contact geometry, this is equivalent to rotating gravity by the inverse of the candidate rotation. The linear program finds the largest multiple of object weight that the contact forces can balance, with zero net moment about the object center of mass. Nonnegative force components along four rays per point approximate the contact friction cone from inside. All points on one finger or the palm share a 3 N normal-force budget. This is an assumed modeling budget, without an actuator torque calibration. The solver reports capacity at both simulated friction and half simulated friction. The recommendation uses the half-friction result and requires capacity of at least one object weight and an increase of at least 0.15 object weights over the current pose. No machine learning is used.

This point-contact calculation follows the wrench-cone construction in [Modern Robotics](https://modernrobotics.northwestern.edu/nu-gm-book-resource/12-2-3-force-closure/). The open-source [Dex-Net grasp quality implementation](https://github.com/BerkeleyAutomation/dex-net/blob/master/src/dexnet/grasping/quality.py) offers a related analytical wrench-resistance calculation. The [6DFC paper](https://goldberg.berkeley.edu/pubs/2020-ICRA-md-6D-Friction-Cones.pdf) models richer soft area contacts. This implementation uses its own point-contact LP and ignores torsional friction, actuator feasibility, contact migration, inertia during the rotation and the reachability of the commanded path. The contact input is simulator truth.

## Results

| Shape | Throws | Original held | Eligible | Recommend tilt at first eligible snapshot | Below to above one weight |
| --- | ---: | ---: | ---: | ---: | ---: |
| Box | 8 | 6 | 6 | 6 | 0 |
| Cylinder | 8 | 7 | 8 | 7 | 0 |
| Ellipsoid | 8 | 5 | 8 | 5 | 0 |
| Rock | 8 | 6 | 7 | 4 | 0 |
| Total | 32 | 24 | 29 | 22 | 0 |

Across all 93 recorded snapshots, 68 were eligible. The median best-angle improvement at the first eligible snapshot was 0.737 object weights. Of the 22 recommendations at that snapshot, 17 chose −10° about the palm y axis. Some recommendations changed direction at later timestamps. This pilot cannot establish a universal tilt.

Of the eight runs that failed the held criterion, three never met the motion and support gate in the sampled window. Five were eligible. Two received tilt recommendations despite already having enough static gravity capacity in the current pose. Both exceeded the 25 mm held-displacement threshold over the run. The other three had a current-pose capacity under one weight at their first eligible snapshot, and the small angles did not bring any of those three up to one weight. Conversely, three successful trials initially scored below one weight. Static capacity therefore neither predicts retention reliably nor shows that a tilt would recover a failing catch.

A controlled active follow-up could branch from stable grabs at a common simulated state and compare no motion, a fixed angle and a scored angle, all at the same duration and joint limits. Such a comparison would test whether contacts survive the path and whether static score gains translate into lower object displacement, better retention and acceptable joint acceleration.

## Reproduce

From the repository root in the project's Python environment:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python -B -m experiments.hold_tilt_shadow --seed 2311 --cases 0 1 4 7 --profiles normal noisy --shapes box cylinder ellipsoid rock --check-baseline --output-dir runs/hold_tilt_shadow
python -B -m unittest experiments.test_hold_tilt_shadow
```

`trials.csv` records every simulation. `snapshots.csv` records eligibility, relative speeds, the winning angles and their score changes. Its `level_load_factor` column is capacity in the current palm pose. `angles.csv` gives each candidate's score at both friction settings. All 134 tests passed on the committed controller plus the new experiment.
