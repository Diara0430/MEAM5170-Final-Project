# Contact material and timestep sensitivity — 2026-12-06

These are **simulation model-sensitivity studies**, not controller improvements or calibrated material measurements. The project hand controller and default model files were not changed. Both studies use the root cuboid experiment with the idealized fixed decision clock: elapsed computations are treated as on time while the modeled plan latency remains. Neither establishes real-time feasibility. The seeds were studied previously, and the small selected set is not an independent estimate of general catching performance.

## Post-contact friction and contact time constant

Eight accepted/contacted fixtures (seeds 21041, 21042, 21044, 21045; cases 0/1) each have baseline, baseline repeat and four parameter alternatives: 48 branches. Pre-contact decisions and controls are replayed through first contact. At the completed step 300 ms after first contact, each branch records qpos, qvel, activation, controls, qacc warmstart, applied forces and time; all snapshots matched baseline exactly for the recorded fields. Other solver caches and controller internals were not exhaustively compared. Parameters are then switched for the next step. The controller law is unchanged, but subsequent contact dynamics and the controller's model-based predictions/feedback can change. An instantaneous post-contact parameter switch is an artificial diagnostic, not a physical material transition.

The dynamic contact geometry has no explicit hand-object pairs; both object and hand geom parameters are changed together. The first subsequent hand-object contact was checked in all 48 branches. Original effective tangential friction coefficient was 1.0; scaling both sides by 0.75 or 1.25 gave effective coefficients 0.75 or 1.25. The baseline positive-format solref was `(0.020 s, 1)`. Time-constant variants set 0.012 s or 0.030 s while preserving damping ratio 1. Both are greater than twice the 2 ms physics step. MuJoCo's [contact mixing rules](https://mujoco.readthedocs.io/en/3.14.0/modeling.html#contact-parameters) and [solref definition](https://mujoco.readthedocs.io/en/3.14.0/modeling.html#reference) explain how these parameters are combined. A different time constant changes effective contact response and damping; it is not an isolated calibrated material stiffness. Because the modified geoms are the whole hand and the object, any hand-hand or object-floor contacts involving them can also be affected.

| Post-contact setting | Held / 8 | Qualified / 8 | Median paired drift change | Drift lower / higher |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 8 | 7 | — | — |
| Tangential friction ×0.75 | 8 | 7 | −0.033 mm | 5 / 3 |
| Tangential friction ×1.25 | 8 | 7 | −0.009 mm | 4 / 4 |
| Time constant 0.012 s | 8 | 7 | −0.242 mm | 4 / 4 |
| Time constant 0.030 s | 8 | 7 | +1.410 mm | 3 / 5 |

Medians are of per-fixture differences. For seed 21044/case 1, increasing the friction coefficient changed recorded maximum drift from 5.51 to 12.47 mm; for seed 21042/case 1, it changed 21.62 to 21.46 mm. This non-monotonic closed-loop response does not establish that higher friction is intrinsically harmful: contact topology, force distribution and controller feedback can all change. All baselines were held, so the study cannot evaluate whether a setting rescues an initially failed case. All baseline/repeat digit, tangent and joint traces were byte-identical; strict held scores, intervention snapshots and first subsequent effective contact settings were validated in every branch.

## Exploratory timestep comparison

Four physical launch fixtures (seeds 21042/21045, cases 0/1) were each run from launch with 2 ms and 1 ms timesteps: 8 captured runs, each with an original and original-repeat branch. Initial launch position, velocity, orientation and angular velocity match across dt within 1e-12. First-contact states were matched only within a given dt, not between dt values; controller updates and discrete contact checks run each physics step, so the 1 ms run also changes control cadence. This is **not a pure numerical convergence test**, and the two groups have independent capture states.

Both dt settings held 4/4 cases under the idealized protocol. Qualified results were 3/4 at 2 ms and 2/4 at 1 ms. In seed 21042/case 1, 2 ms gave 21.62 mm drift and 3.77 rad/s² peak arm acceleration; 1 ms gave 12.46 mm and 4.27 rad/s², exceeding the project 4 rad/s² limit. This illustrates that smaller drift and a finer step do not automatically produce an improved compliant result. All original/repeat digit, tangent and joint traces were byte-identical within their dt in this run; all scored branches were checked against their recorded held verdict.

The English figures are `material/analysis/material_sensitivity.png` and `timestep/analysis/timestep_exploration.png`. All forces, friction ratios and speeds are simulated, not hardware calibrated. Changing contact parameters partway through a grasp can itself introduce transients, and the total sample is too small for population claims. No default contact setting was changed, and no machine learning was used.

## Reproduce

From the project root, with single-thread BLAS and serial execution:

```powershell
python -B -m experiments.contact_parameter_sensitivity --seeds 21041 21042 21044 21045 --cases 0 1 --output-dir <new-material-dir>
python -B -m experiments.analyze_contact_parameter_sensitivity --input-dir <new-material-dir> --output-dir <new-material-dir>/analysis
python -B -m experiments.timestep_exploration --seeds 21042 21045 --cases 0 1 --output-dir <new-timestep-dir>
python -B -m experiments.analyze_timestep_exploration --input-dir <new-timestep-dir> --output-dir <new-timestep-dir>/analysis
```

Each output directory must not already exist. Raw CSV traces, per-branch scores, snapshots, effective contact data, launch fixtures and metadata are included. `experiments.test_contact_parameter_sensitivity`, `experiments.test_contact_solver_sensitivity` and `experiments.test_analyze_full_hold_drift` passed (10 tests). To assess physics convergence alone, future work needs a fixed physical control cadence, matched parameter/initial-state handling, and a finer-step series, with the numerical constraints and timing measured separately.
