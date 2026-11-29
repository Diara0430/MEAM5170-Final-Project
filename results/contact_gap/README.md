# Post-contact fingertip-to-box gap forecast

## Purpose and assumptions

This shadow experiment builds on the contact-reset estimator in `results/contact_reset`. It asks whether a simple robot-motion prediction helps estimate the future distance between a fingertip body origin and the moving box. It changes **no controller commands** and does not test whether the object can be grasped or retained.

On each sampled post-contact frame, the same fingertip is selected for both comparisons: the body origin with the smallest distance to the box estimated *at that time* by the contact-reset camera. The selection may choose an already loaded digit and is not a grasp policy. Both methods use the same predicted box at the future horizon:

* Frozen robot: keep the current measured fingertip position fixed.
* Constant joint velocity: integrate the current simulated arm and finger joint velocities to 20 or 50 ms, clip limited hinge/slide positions to the model ranges, then evaluate forward kinematics. This ignores torque, acceleration, commanded changes, collisions and contact forces. Joint position and velocity are assumed ideal, instantaneous simulator measurements; realistic encoder noise and latency are not modeled. Projected joint positions are not a feasibility or safety certificate.

The estimated box comes from a shadow camera every 20 ms, with Gaussian noise and delivery latency: normal 2 mm, 1 degree and 20 ms, or noisy 4 mm, 2 degrees and 40 ms. After the first completed-step hand contact, the estimator discards pre-contact history for motion fitting and waits for three post-contact delivered frames; during this wait it holds the latest delivered pose. The contact flag is an ideal simulation signal. Camera occlusion, missed detections, calibration errors, contact-detection delay and noise in robot state are not simulated. Simulator truth supplies the artificial camera measurements and separately scores predictions after the run; the forecast never uses the future state. The existing controller still has simulator-derived signals elsewhere.

The gap is the Euclidean distance from the fingertip body origin to the **solid box**, zero when the origin is inside. This is not distance between collision geometries, contact force, slip, a reachable path or an adequate holding condition. The known box has aligned half-sizes 32, 21, 17 mm; the script rejects a changed geometry. Fingertip position error is separately measured against that same body's future simulated origin. The forecast window is the first 240 ms after first hand contact, with 20 and 50 ms horizons. Cases without a valid forecast and future frame, outside the time window, or at/after ground contact are excluded. Early/late refers to the forecast start, not the full horizon. Some throws have unaccepted plans; all runs are retained in the trial table. Recording adds workload and can affect deadline-sensitive planning, so the logged catch results are not a controlled comparison of active policies.

## Results

The pilot used seed 1361, two cases. Independent evaluation used seeds 1371 and 1372, eight cases each and both noise profiles: 16 physical throws, 32 simulation runs, 649 scored snapshots. Each profile/horizon/phase has samples from all 16 throws; repeated snapshots from a throw are correlated. The median gap errors below are in millimeters, frozen robot / constant joint velocity:

| Profile | Horizon | Start 0–80 ms after contact | Start 80–240 ms after contact |
| --- | ---: | ---: | ---: |
| Normal | 20 ms | 6.7 / 10.3 | 7.4 / 4.3 |
| Normal | 50 ms | 11.3 / 15.9 | 16.9 / 7.3 |
| Noisy | 20 ms | 13.8 / 21.0 | 9.3 / 8.4 |
| Noisy | 50 ms | 14.7 / 26.7 | 23.1 / 12.7 |

For 50 ms late samples, constant joint velocity reduced the within-throw median gap error in 12/16 normal and 14/16 noisy throws. In the first 80 ms, it did so in 5/16 and 3/16 throws, respectively. Although the normal 50 ms early **fingertip-position** error median improved from 24.1 to 8.2 mm, the corresponding gap error worsened from 11.3 to 15.9 mm. Better tip prediction does not ensure a better relative gap estimate when box prediction also has error. This experiment does not isolate a unique physical cause of the gap degradation.

Uncertainty remains substantial: the noisy, early, 50 ms constant-velocity gap error has a 103.6 mm P90, and the contact-reset box center forecast has a 72.5 mm median error in that group. In all 649 scored snapshots, no predicted joint position required clipping; this says nothing about acceleration, torque or collision feasibility. Only 15/63 normal and 0/64 noisy early samples had enough delivered post-contact frames for a refitted object velocity. Every stored position and rotation timestamp satisfied the configured delivery latency, and all `reset_ready` samples had at least three delivered post-contact position frames.

![Post-contact gap forecast](summary.png)

`forecasts.csv` records the selected digit, observation timestamps, reset readiness, clipping counts, future true gap, per-method errors, and object-pose errors. The true future quantities are evaluator outputs, not inputs. `summary.csv` includes medians, P90, sample counts and paired snapshot counts. `trials.csv` includes all outcomes and existing first-100-ms peak normal force, peak arm acceleration and joint margin; no active controller was compared.

## Reproduce

From the repository root in the existing project environment:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python -m experiments.contact_gap_forecast --seeds 1371 1372 --cases 8 --output-dir runs/contact_gap
python -m unittest experiments.test_contact_gap_forecast
```

Real solver deadlines can cause rerun trajectories and results to vary. Before an active controller experiment, assess observation occlusion and delay, uncertainty-aware handling during impact, and a finger-surface metric based on collision geometry and contact state. Then compare original, shadow and bounded active actions on fresh throws, including retention/slip, contact forces and arm and hand limits. This work uses mechanics and control calculations, without machine learning.
