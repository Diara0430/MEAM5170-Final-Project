# Matched regression contact search: detailed cuboid-contact evidence

## Setup

We ran eight newly captured attempts of the **same** seed 1901/case 3/noisy throw, using `experiments.contact_geometry_audit`. Each eligible attempt branches to original, original-repeat, observational shadow, and experimental phase-delay policies. All eight captures were accepted and produced first contact; all 32 branch checks recorded identical qpos, qvel, actuator activation and controls at first contact (maximum difference 0). Solver internals and Python controller state are not fully captured, and post-contact behavior remains live. Captures are not independent trajectories: the same throw is repeated, and planner/timing differences can result in different subsequent states.

The four active-failure/original-success attempts were captures 1, 2, 3 and 6. Their original-contact logs have identical SHA-256 hashes to one another, as do their active-contact logs. They represent **one repeated recorded contact outcome**, not four independent regression cases. Of the other four captures, capture 4 was held by both policies and captures 5, 7 and 8 failed under both. Original, shadow and original-repeat agreed on retention in all eight. These small, targeted results do not estimate general catch success.

## Capture 1: when support changed

The existing loaded threshold is 0.02 N per solver contact. Contact-point rows are indexed by step-start time; digit trace rows are post-step time, 2 ms later. The last loaded point within 0–300 ms was at 236 ms in the active branch; the original still had loaded points at 300 ms (right-censored). The active digit log last records a nonzero loaded mask at 238 ms post-step and first reports floor contact at 586 ms. This is loss of *detected load*, not an exact geometric separation time, and only hand-object load is counted.

For the 200–240 ms window, the following scalar impulses are sums of nonnegative normal-force magnitudes times 2 ms; their different directions mean they are not net vector impulses. The positive/negative relative velocities describe separation/approach along the object-oriented normal; values are force-weighted across contacts and steps, not measurements after contact has vanished.

| Group | Original loaded steps / scalar impulse | Active loaded steps / scalar impulse | Original / active normal relative velocity |
| --- | --- | --- | --- |
| Middle | 20 / 0.887 N s | 5 / 0.043 N s | +0.010 / +0.435 m/s |
| Palm | 20 / 0.817 N s | 6 / 0.048 N s | −0.020 / −0.100 m/s |

A force-weighted mean middle-contact position in object coordinates during 160–200 ms was approximately (29.6, 3.0, 3.2) mm for original and (28.5, −6.6, 16.2) mm for active. The contact manifolds may contain multiple points and migrate over the cuboid surface, so a force-weighted mean is not a tracked point, and this difference is not proof that a particular face caused the failure. See `analysis/windows.csv` for the other digits, windows, velocities and positions.

This case shows a different contact history and a large reduction in detected middle/palm load before the object reaches the floor. The positive active middle normal speed is consistent with relative separation in the remaining loaded point-steps, but cannot establish that it caused the loss. Earlier trajectories and contact forces also differ. Neither these observations nor the repeated hashes prove a controller generalizes; no active feedback was introduced or promoted. The next test needs new physical throws with matched first-contact branches and continuous geometric gap measurements when load is absent. A bounded early recovery rule should only be assessed after its observable signal, trigger and actuator/impact limits are defined, using independent held-out launches and no machine learning.

## Reproduce

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MPLBACKEND='Agg'
python -B -m experiments.contact_geometry_audit --seed 1901 --case 3 --profile noisy --captures 8 --output-dir runs/regression_contact_search
python -B -m experiments.analyze_regression_contacts --input-dir runs/regression_contact_search --output-dir runs/regression_contact_search/analysis
python -B -m unittest experiments.test_regression_contacts
```

`captures.csv` includes ineligible attempts; `trials.csv` retains every eligible policy. `analysis/pairs.csv` records status, last loaded times and SHA-256 contact-log fingerprints. Each capture contains the complete per-policy contact data for the first 300 ms and recorded digit/joint traces. Contact geometry, normal forces and velocities are simulation quantities, not calibrated real sensors. `mjContact.frame` points from geom 1 to geom 2, as specified by the [MuJoCo data types documentation](https://mujoco.readthedocs.io/en/3.9.0/APIreference/APItypes.html); the observer reverses it where needed to use a consistent object-separation sign. [Feedback control for grasping](https://groups.csail.mit.edu/robotics-center/public_papers/Dai16.pdf) motivates tracking object dynamics during finger closure, but does not validate a solution for this simulation. No external code was copied.
