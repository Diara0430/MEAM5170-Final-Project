# Offline gravity-wrench diagnostic for matched cuboid catches

## Research and implementation

The diagnostic is independently implemented from classical contact mechanics; no third-party code was copied. [CoorGrasp](https://ada-grasp-ctrl.github.io/) motivated examining multi-contact wrench balance and coordinated contact, while [TacDexGrasp](https://arxiv.org/html/2603.07040) motivated examining contact-force and friction assumptions. Their complete methods and tasks differ from this diagnostic; TacDexGrasp's full system includes a learned grasp-pose module, which is not used here. CoorGrasp's public repository states that it has no project-wide source license. [MuJoCo's contact documentation](https://mujoco.readthedocs.io/en/stable/computation/index.html) describes normal and tangential contact bases and distinguishes elliptic and pyramidal friction cones.

The project already has a separate online experimental force-correction QP in `controllers/friction_hold.py`, including a grasp matrix, friction constraints and actuator-torque approximations. This study does not replace or activate it. It adds a separate **offline, gravity-only** diagnostic to inspect recorded contact geometry; it does not issue hand commands.

## Simplified model and scope

Every 20 ms after first hand contact, record the actual MuJoCo hand-object contacts with at least 0.02 N normal load, their positions relative to the object center of mass, contact-frame basis, anisotropic friction coefficients, current force, and object velocities. `states.csv` retains zero-loaded-contact samples; `contacts.csv` retains individual selected contacts. The frozen geometry is analyzed after each simulated branch finishes, not within that branch's control loop.

For each selected point contact, construct four force rays along an inscribed friction pyramid. Nonnegative ray weights define force on the object; the grasp map adds each force and its moment arm about the object center. A linear program minimizes the infinity norm of the six component residuals relative to a wrench that balances gravity with zero moment. Force components are normalized by object weight, moment components by weight times the box half-diagonal. The `within_tolerance` column means this *specific approximate LP* achieves normalized component residual <= 1e-5. `no_loaded_contact` is recorded separately: the zero-contact gravity residual is 1 by definition, not a numerical solver failure.

The physical model has mass 0.06 kg. Each contact is given an **assumed**, independent 12 N or 100 N normal-force cap; neither is measured actuator capability. Friction is tested at the simulation's recorded value or half that value. These are sensitivity assumptions, not validated estimates. The LP assumes fixed loaded point contacts, ignores object acceleration, angular dynamics, torsional contact friction, actuator and joint-torque limits, and the ability of the real hand to realize the proposed force. Conversely, the finite inner friction pyramid, caps and restriction to currently loaded points can rule out solutions permitted by other models. Therefore **passing is not proof of stable or actuable grasping, and failing is not proof that the actual dynamic grasp must fail**. No-loaded-contact only means no contact passed the current load threshold; it does not prove no geometric contact is present.

`interval_accel_m_s2` is the norm of velocity change over the previous 20 ms divided by 20 ms. It is an interval average, not instantaneous acceleration or a measured contact force. Object angular speed and this average indicate where gravity-only assumptions are questionable; they do not turn the LP into a dynamic model.

## Focused paired observations

Re-capture 1901/case 3/noisy and 1902/case 0/normal twice each. These are selected difficult conditions, with newly generated decisions, not exact replays of earlier archived captures. Each capture was branched into original, repeat, shadow and active experimental contact-phase controller. All 16 branches matched captured first-contact `qpos`, `qvel`, `act` and `ctrl` exactly, though other MuJoCo/controller internal states were not compared and post-contact deadlines remain live. Original/repeat/shadow held in all four captures; active fell in all four. A repeat branch in 1902/capture 1 recorded one deadline miss, so hold equivalence does not mean all timing was identical.

At 300–500 ms after first contact, sampled every 20 ms, there are 20 shared snapshots per condition (10 per capture). In each condition, original had loaded contacts at all 20 shared snapshots and active had none at all 20. With 12 N/contact and the full recorded friction, the simplified gravity-only LP was within tolerance at 20/20 original snapshots and 0/20 active snapshots. The active result is dominated by the absence of selected loaded contacts, so it does not show that a more accurate optimizer would rescue a detached object.

At half recorded friction, the same 1901 original snapshots were within tolerance at 2/20, while 1902 was 20/20. This is a sensitivity result under an artificial friction change, not a friction sweep of the MuJoCo dynamics: the trajectories and contact forces were **not** re-simulated with reduced friction. It demonstrates that the offline score depends strongly on assumptions.

The data also show why a gravity-only score should not guide initial impact control without further work. In 1901/capture 1, the initial object speed was 4.75 m/s and the norm of its 20 ms interval-average velocity change at the next snapshot was approximately 254 m/s²; its angular speed reached over 60 rad/s. These are simulated values for one selected case and timestep. A static wrench solution at such a moment does not account for inertial wrench or transients. The observed results do not establish that the LP can predict a drop in advance, nor do they prove the previous feedback action alone caused the loss.

## Verification and next step

Five tests cover a centered supporting contact, inadequate normal cap, unbalanced torque from an offset contact, opposed contacts with and without friction, and invalid/no-contact input. The stored CSVs were independently reloaded to reconstruct **all 2,440 assumption-specific outputs** over 610 recorded snapshots; numerical values and statuses matched within 1e-8. This validates serialization and repeatability of the diagnostic, not its dynamic assumptions or force realizability.

The next useful step is an offline dynamic residual: estimate mass times measured acceleration and angular-momentum change with a documented synchronized sampling method, compare them to the measured summed contact wrench and gravity, and quantify residuals and uncertainty before optimizing any new controller. Then investigate the no-contact intervals and recovery in matched branches; do not add simulated forces to the object or enable a new force controller based on this static LP alone. Any future joint-level force allocation must include modeled actuator constraints, contact switches, observation latency, realistic friction uncertainty and closed-loop deadline checks. No machine learning is used.

## Reproduce

```powershell
cd 'C:\Users\gaoqi\Documents\GitHub\MEAM5170-Final-Project'
$env:OPENBLAS_NUM_THREADS='1'
$env:MPLBACKEND='Agg'
& 'D:\test code\.venv\Scripts\python.exe' -B -m experiments.matched_wrench_probe --seed 1901 --case 3 --profile noisy --captures 2 --output-dir results/my_wrench_probe
& 'D:\test code\.venv\Scripts\python.exe' -B -m experiments.analyze_wrench_probe --input-dir results/my_wrench_probe --output-dir results/my_wrench_probe/analysis
& 'D:\test code\.venv\Scripts\python.exe' -B -m experiments.verify_wrench_probe --input-dir results/my_wrench_probe
```

The run records no video and does not enable an experimental controller by default. English figure `analysis/gravity_diagnostic.png` compares the first recaptured original and active trajectories up to their common final recorded time. Read `trials.csv` for outcomes, `analysis/paired.csv` for common timestamps, and `analysis/summary.csv` for assumptions and coverage.
