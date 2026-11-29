# Contact-triggered pose estimator reset: shadow experiment

## Method

This follows `results/post_contact_forecast`. The existing controller stops camera updates at first hand contact. This experiment runs a **separate shadow camera** continuously and does not send its estimates or commands to the hand or arm. A completed MuJoCo contact event triggers a reset: position and orientation measurements captured at or before the contact timestamp are excluded from the new velocity fits. Until at least three **delivered** post-contact frames are available for both position and orientation, the estimator holds the latest delivered measurement. Afterwards it extrapolates a least-squares constant linear and angular velocity using up to the last four post-contact measurements.

Contact detection uses ideal completed-step simulation contact; it is not a validated tactile sensor. Camera samples are every 20 ms, with normal position noise 2 mm, rotation noise 1 degree and latency 20 ms, or noisy 4 mm, 2 degrees and 40 ms. Occlusion, missed detections, camera calibration errors, contact detection delay and jitter are not simulated. Position and orientation are evaluated 20 or 50 ms into the future. Measurements are produced by perturbing MuJoCo pose and queuing them; the predictor reads only delivered frames. Exact future pose is separately used for offline scoring. The existing controller and its other simulator-derived signals are unchanged; this does not demonstrate a real-camera grasp system.

For each sampled start time between first contact and 240 ms, the comparison uses identical observations, physical state, horizon, and fingertip-body-origin query for three methods: hold latest measurement; extrapolate without reset using the prior position and orientation histories; and reset with the fallback described above. Samples with missing observations, no valid future state, an endpoint outside the 240 ms window or ground contact at/before the endpoint are excluded. Early/late bins are based on start time, not the entire prediction interval. Since each case contributes repeated samples, snapshots are not independent trials. Forecasts include runs where the arm plan was not accepted; all trial outcomes remain in the CSV. The common queried finger is selected using the unreset present-time forecast, so surface metrics do not compare independent finger-selection policies.

Center error is Euclidean distance to the future center. Surface error is the absolute signed distance of a projected point to the actual future box, not a material-point error, finger-to-object gap, reachability test or guarantee of force-closure. The box's known aligned half-sizes are 32, 21 and 17 mm; geometry changes cause the experiment to fail rather than silently use the wrong shape. The tracker assumes constant velocity and ignores contact dynamics. Recording overhead can affect deadline-driven arm planning; hold, force and joint metrics in `trials.csv` are not a causal evaluation of this estimator.

## Results

Pilot: seed 1341, two cases. Independent evaluation: seeds 1351 and 1352, eight physical throws each, normal and noisy profiles (32 simulation runs); 635 scored snapshots, with all 16 throws represented in each profile and horizon/bin. The table reports center-error median in millimeters: latest measurement / velocity without reset / contact reset.

| Profile | Horizon | Start 0–80 ms after contact | Start 80–240 ms after contact |
| --- | ---: | ---: | ---: |
| Normal | 20 ms | 22.2 / 125.9 / 26.7 | 18.9 / 9.1 / 9.1 |
| Normal | 50 ms | 34.0 / 230.2 / 36.3 | 33.2 / 16.4 / 16.4 |
| Noisy | 20 ms | 71.5 / 194.3 / 71.5 | 27.3 / 21.1 / 19.8 |
| Noisy | 50 ms | 77.7 / 324.0 / 77.7 | 42.0 / 33.0 / 30.3 |

For each profile and horizon, the reset lowered the within-throw median center error relative to unreset extrapolation in 15 of 16 early throws. This is exploratory and not evidence of improved capture. In early snapshots, reset was ready in only 15/63 normal samples and 0/62 noisy samples, so much of its apparent gain comes from the hold-latest fallback. Compared with holding the latest measurement, the normal 50 ms early median is slightly worse (36.3 vs 34.0 mm); reset does not remove observation delay. Among scored snapshots, first readiness occurred 62–80 ms after contact for normal and 82–100 ms for noisy. These ranges describe available recorded samples, not guaranteed real-time deadlines. In noisy early 50 ms samples, reset P90 remains 239.8 mm. Even after 80 ms, noisy 50 ms reset P90 is 79.6 mm.

![Contact reset forecast errors](summary.png)

`forecasts.csv` includes paired metrics, camera timestamps, reset readiness and counts of delivered post-contact position frames. All 635 timestamps were checked against their profile's latency and every ready row had at least three delivered post-contact position frames. `summary.csv` includes median and P90, sample and throw counts, and paired snapshot comparisons. `trials.csv` retains every simulation outcome and existing first-100-ms normal force, arm acceleration and joint margin. Do not interpret these as an active-controller comparison.

## Reproduce

From the repository root in the project environment:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python -m experiments.contact_reset_forecast --seeds 1351 1352 --cases 8 --output-dir runs/contact_reset
python -m unittest experiments.test_contact_pose_reset
```

Planning uses real execution deadlines, so trajectories and counts can differ across machines and runs. Next, quantify whether post-contact observations predict a useful **future fingertip-to-surface gap**, including finger movement and confidence/occlusion. Design a conservative contact-conditioned action only if this assessment supports it, then compare original, shadow, and active policies on fresh throws for retention, slip, force and joint limits. Do not promote this estimator or its thresholds as a default controller based solely on this shadow experiment. No machine learning is used.
