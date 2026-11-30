# Matched contact geometry and relative-motion audit

## Purpose and method

This observer-only study adds per-contact object-frame positions, contact normals, normal force, normal relative velocity and tangential relative speed to newly captured matched cuboid catches. It evaluates the original, original-repeat, shadow, and experimental contact-phase policies from each newly captured first-contact state. No machine learning or controller modifications are used. It does not replay the archived captures in `phase_loss_audit`: the arm planner and timing may vary on each new capture. The recorded first-contact `qpos`, `qvel`, actuator activation and controls agreed within 1e-9 in all 16 branches, but solver/controller internal states are not fully matched and post-contact behavior remains live.

The logs use MuJoCo contact geometry and forces from the completed physics step and generalized velocity saved before the step. The timestamp is the **step start** relative to first contact; digit and joint traces use post-step timestamps (2 ms later). A positive separating speed means object and hand move apart along the oriented normal at that solver contact; a negative value means approach. These velocities are contact-point instantaneous estimates, not tracked material points or proof of actual sliding. Contact positions are in the simulated object body frame, not estimated camera measurements. Only contacts with solved normal load at least 0.02 N are logged; a missing contact record does not measure the gap, prove physical separation, or rule out an unloaded contact. The 2 ms timestep is enforced by the audit.

In `summary.csv`, each half-open window is weighted by normal force across included point-steps. Scalar normal impulse sums all contact normals times 0.002 s; contacts can have different directions, so this is not a net vector impulse. Multiple solver contacts in one step are distinct rows; point samples and captures must not be treated as independent statistical trials. A missing mean means no loaded contact in that window, not zero speed. All reported forces, positions and velocities are simulation diagnostics, not calibrated real-world sensors.

## Results

Four fresh captures were eligible. All policies passed the first-contact state check; original, repeat and shadow agreed in held outcome for every capture. The policies had the following results:

| Condition | Captures | Original held | Experimental phase policy held | Original qualified / active qualified |
| --- | ---: | ---: | ---: | ---: |
| 1901, case 3, noisy | 2 | 2 | 2 | 1 / 1 |
| 1902, case 0, normal | 2 | 0 | 0 | 0 / 0 |

In 1902/capture 1, the original had no loaded middle, ring or palm point in the 180–240 ms window; the active policy had one ring point-step and 12 palm point-steps, while neither retained the object. Capture 2 had sparse contact for both. This describes the measured contact threshold, not the exact time or location of separation. The new 1902 original outcomes differ from previously archived reruns, which illustrates why distinct captures cannot be compared as if they were the same trajectory. This sample contains no matched original-success/active-failure comparison; it does not identify a successful recovery rule or support changing the default controller.

Detailed per-step contact CSVs, digit traces and joint traces are retained under each capture, including all four branches. The next useful experiment is to acquire matched original-success/active-failure cases and calculate contact-point geometry and normal motion just before the final loaded-contact loss, with explicit coverage and repeat/shadow checks. A free-space gap or recapture intervention requires separate geometric instrumentation when no contact is loaded.

## References

[Adaptive grasping of moving objects through tactile sensing](https://pmc.ncbi.nlm.nih.gov/articles/PMC8705289/) motivates observing contact during moving-object acquisition; its gripper and experimental conditions differ from this project. [Real-Time Force Regulation for Whole-Hand Dexterous Grasping](https://arxiv.org/abs/2609.30082) uses repeated contact-dependent force optimization under actuation and friction constraints; this study does not implement that method. [ROBOTIS tactile feedback documentation](https://docs.robotis.com/technical-story/robotis-hand-tactile-feedback-grasping/) describes practical force and contact-position feedback, but notes that its optimization-based controller source is not provided. No external code was copied.

## Reproduce

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MPLBACKEND='Agg'
python -B -m experiments.contact_geometry_audit --seed 1901 --case 3 --profile noisy --captures 2 --output-dir runs/geometry1901
python -B -m experiments.contact_geometry_audit --seed 1902 --case 0 --profile normal --captures 2 --output-dir runs/geometry1902
python -B -m experiments.analyze_contact_geometry --inputs runs/geometry1901 runs/geometry1902 --output runs/geometry_summary.csv
python -B -m unittest experiments.test_contact_geometry
```

Captures, deadline behavior, and outcomes can change on rerun. `captures.csv` preserves ineligible attempts, and `trials.csv` retains each eligible policy branch and its state-match error.
