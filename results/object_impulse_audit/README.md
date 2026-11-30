# Object impulse and angular-momentum audit

## Source and purpose

The prior gravity-only contact-geometry LP could not represent impact inertia. This independently implemented offline diagnostic records the object momentum change and the modeled external impulses in each MuJoCo step, without changing any controller. The sign and coordinate conventions were checked against [MuJoCo contact-frame documentation](https://mujoco.readthedocs.io/en/stable/programming/simulation.html#contacts), its [equations of motion](https://mujoco.readthedocs.io/en/stable/computation/index.html), and the documented local-frame angular velocity of free joints. It is not a copy of an external control implementation and uses no machine learning.

## Method and limitations

The modeled cuboid has mass 0.06 kg, body-origin center of mass, 2 ms timestep and MuJoCo `implicitfast` integration. For every physical step after first hand contact up to 800 ms or termination:

1. Record the free joint's pre-step and post-step velocity. Linear momentum uses the world-frame free-joint linear velocity. Angular momentum is calculated in world coordinates using the box inertia, body/inertial rotations and the local-frame free-joint angular velocity before and after the step.
2. Before refreshing forward kinematics, transform each active object's solver contact force **and contact torque** from its contact frame to the world frame, apply the action/reaction sign, and sum the force and moment about the object COM. Include hand, floor and other object contacts. Add gravity and explicit `xfrc_applied` at the object COM.
3. Compare change in linear/angular momentum against timestep times the corresponding summed modeled wrench. Save vector components, norms, object-speed information, contact counts and residuals. Free-joint generalized applied, passive and actuator forces are checked separately for unmodeled input; all were zero in the recorded trials. Models with an offset COM are intentionally rejected by this implementation.

The callback must run after `mj_step` but before any `mj_forward` or `mj_kinematics` call refreshes position-dependent data: contact geometry and `xmat` correspond to the beginning of the step, whereas `qpos`/`qvel` have advanced. A separate check compares reconstructed contact force and torque with `qfrc_constraint`; these are different representations from the **same solver**, not independent force sensors. Angular momentum is calculated at discrete endpoints and the integrator uses an implicit method, so a nonzero angular residual is expected; it must not be treated automatically as an unmodeled physical torque. Potential additional constraints or numerical/model effects must be checked before interpreting residuals. None of these simulated forces are calibrated real-hardware measurements.

`normal_load_sum_N` sums nonnegative contact normal-force magnitudes. `contact_force_N` is the norm of the vector sum of all contact forces. Their integrals are not interchangeable: contact forces can cancel across contact points and time. A zero **net** contact force does not mean no contacts; the separate `loaded_contact_count` uses the existing 0.02 N per-contact threshold.

## Focused matched trials

Re-capture 1901/case 3/noisy and 1902/case 0/normal twice each; these are selected difficult cases, not the previous archived captures or a general benchmark. Each captured state was branched to original, original repeat, shadow and experimental active feedback. All 16 branches matched first-contact `qpos`, `qvel`, `act` and `ctrl` to recorded precision; other MuJoCo and Python internals were not compared. In this set original/repeat/shadow held, while all four active branches fell; post-contact timing was live and some deadlines varied. The result should not be generalized to other throws or shapes.

For the first 1901 capture, 0–100 ms after contact, the original branch's sum of normal-load magnitudes integrated over time was 18.53 N s, while the magnitude of the **vector-integrated net contact impulse** was 0.437 N s. This contrast illustrates why a summed contact load cannot simply be interpreted as a net impulse. In the same capture, during 300–500 ms the active branch had no contacts above the 0.02 N threshold in all 100 sampled steps, and its object linear momentum changed by 0.11772 N s, matching the magnitude of the gravity impulse `0.06 × 9.81 × 0.2` for that window. The original branch had loaded contact at all 100 steps and momentum change of 0.00778 N s. These observations describe the simulated trajectories after the branches had already diverged; they do not isolate the cause of lost support or predict it in advance.

The largest recorded single-step linear momentum residual in the selected runs was approximately 1.85e-16 N s. The largest angular momentum residual was approximately 4.74e-6 N m s. The largest contact-frame conversion difference relative to the same solver's generalized constraint force was below 1e-13 N for force and 1.2e-15 N m for torque. These values verify bookkeeping and coordinate consistency for the evaluated model, not real-world accuracy or a universal numerical error bound.

## Verification

Tests cover free fall, principal-axis rotation, an applied world force, a box hitting the floor, off-axis rotation and contact torque, rejection of offset COM, and a timestep refinement check for non-principal free rotation. In one analytic free-rotation setup, halving 2 ms to 1 ms reduced the single-step angular residual from approximately 1.30e-8 to 3.25e-9 N m s. This supports reporting integration sensitivity, not attributing every contact-case residual to integration alone.

The independent CSV bookkeeping checker reconstructed all vector impulse equations and norms for 5,978 recorded steps. It verifies stored arithmetic, not sensor realism or hidden simulator state.

## Next

Use the synchronized impulse traces to compare **where** the contact load and torque change before the 228–254 ms support-loss window, then test a narrowly scoped, force-limited recovery in shadow and matched branches. Any new control must respect joint limits, contact changes, delayed/uncertain sensing and calculation deadlines; first evaluate whether it maintains support without increasing rebound. The present audit changes no controller and does not by itself improve catch or retention success.

## Reproduce

```powershell
cd 'C:\Users\gaoqi\Documents\GitHub\MEAM5170-Final-Project'
$env:OPENBLAS_NUM_THREADS='1'
$env:MPLBACKEND='Agg'
& 'D:\test code\.venv\Scripts\python.exe' -B -m experiments.matched_object_impulse --seed 1901 --case 3 --profile noisy --captures 2 --output-dir results/my_object_impulse
& 'D:\test code\.venv\Scripts\python.exe' -B -m experiments.analyze_object_impulse --input-dir results/my_object_impulse --output-dir results/my_object_impulse/analysis
& 'D:\test code\.venv\Scripts\python.exe' -B -m experiments.verify_object_impulse --input-dir results/my_object_impulse
```

`impulses.csv` contains per-step vectors; `analysis/windows.csv` contains the 0–100, 100–300 and 300–500 ms summaries. The English figure shows the first capture's original and active branches over their shared observation. Captures, misses and fall times remain in `captures.csv` and `trials.csv`; no video is saved.
