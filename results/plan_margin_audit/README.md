# Offline selected-trajectory margin comparison

## What was tested

For each captured rolling MPC state, rerun the unchanged fresh solver and experimental checked reuse with the same input. On each selected reference trajectory, sample joint position and speed at 101 points, and run MuJoCo forward kinematics and contact detection at 21 points, excluding projectile contacts just as the original planner does. Calculate the minimum joint-position and speed margins, maximum sampled non-projectile penetration, and nonlinear endpoint-to-target error.

This checks reference geometry, not dynamic tracking, continuous swept collision, impact, friction, sliding or post-contact retention. Collision distances are available only for reported contacts: zero sampled penetration does **not** establish positive clearance. The projectile is frozen at the captured input pose for these probes. Instrumented collection changes execution timing, and checked reuse is still disabled by default.

## Results

Seeds 1901 and 1902, cases 0–3, normal and noisy observations: 16 runs and 64 captured states. Both solvers selected a plan in 61 states and neither did in three. The fresh replay matched the captured plan and feasible count in 64/64, as did the checked-reuse plan against fresh at 1e-7.

For the 61 paired selected plans, target positions and intercept times matched in the stored precision, and the largest sampled joint-reference difference was 1.19e-11 rad. The smallest sampled fresh joint margin was 0.139 rad. The largest fresh endpoint error was 9.27 mm. The lowest sampled speed margin was -4.86e-5 rad/s; this is a small excess relative to the nominal speed limit and falls inside the controller's separate +0.0002 rad/s sampled check tolerance. The largest detected non-projectile penetration at the 21 sampled poses was zero in both modes. Results are case-limited and do not prove continuous safety.

These results do not eliminate previously observed candidate-level numerical differences. Some discarded candidates differed; this experiment evaluates selected plans only. No conclusion about catch success or slip improvement follows from the margin comparison.

## Watch one complete cuboid simulation

From PowerShell, first go to the repository root. The viewer script runs the regular `shape_catch` pose/original-hand scenario; it does not show the experimental solver comparison above. It stores frames only in memory.

```powershell
cd 'C:\Users\gaoqi\Documents\GitHub\MEAM5170-Final-Project'
& 'D:\test code\.venv\Scripts\python.exe' -B -m experiments.view_box_catch --seed 1701 --case 0 --speed 0.25
```

The window opens after the simulation finishes and loops at quarter speed. Close the window to stop. Use `--speed 0.5` for half speed or `--case 1` for another trajectory. `--headless` checks simulation only. One headless run yielded `accepted=1`, `held=1`, `qualified=0`; this is not a fully qualified catch and runtime-dependent outcomes may vary.

On the test computer, Windows application-control policy blocked MuJoCo's `_simulate` viewer DLL, so graphical playback could not be verified here. If the same policy error occurs in the user's session, the policy owner must permit the component; `--headless` cannot display the scene. This experiment does not bypass system policy.

To reproduce the numerical study:

```powershell
python -B -m experiments.plan_margin_audit --seeds 1901 1902 --cases 0 1 2 3 --profiles normal noisy --output-dir results/my_plan_margin
```
