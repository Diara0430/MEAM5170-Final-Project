# Cuboid catch drop diagnosis

## Method

Run the regular `shape_catch` pose/original-grasp cuboid controller without a viewer. The existing `DigitAudit` records per-digit normal loads, a geometric opposition proxy and raw finger contact at each physics step. `ContactMotionAudit` records normal force, tangential contact-relative speed, and the ratio `||Ft||/(mu*Fn)` for sufficiently loaded contacts; force is taken from the just-completed MuJoCo step and contact velocity uses the stored pre-step generalized velocity. The selected proximal joint angles and velocities are recorded separately. The same run also uses the drop monitor.

The opposed-contact proxy requires at least two differently grouped contacts of at least 0.02 N, contact positions on opposite sides of the object center, and opposing normals; `stable_opposed` requires this geometry for 6 ms. It is an experimental proxy, not proof of force closure. Contact-motion timestamps use the pre-step time, while digit and joint samples use post-step time (one 2 ms step later). Force and friction values are simulation results, not calibrated real-hardware measurements. A friction ratio or high tangential speed alone does not establish the full cause of a drop.

## Observations

The final small diagnostic set used seeds 1701 and 1702, cases 0 and 3, normal observations and two reruns each (8 runs). Six met the existing `held` criterion and two touched the floor after hand contact. These repeated runs share seeds and scenarios; this is not a general catch-rate estimate. The same seed/case produced different outcomes across reruns. Physical contact states and applied-plan histories were not matched; no causal controller comparison is claimed.

For seed 1701, case 3, both runs first contacted at 1.162 s:

| Measurement | Held run | Dropped run |
| --- | ---: | ---: |
| Floor contact | No during observation | 1.818 s |
| Last detected load above 0.02 N after contact | 2300 ms | 272 ms |
| Fraction of first 100 ms satisfying stable opposition proxy | 86% | 0% |
| Maximum outward-speed proxy at 80–200 ms | 0.169 m/s | 0.657 m/s |
| Peak absolute proximal speed among index/middle/ring in first 200 ms | 9.73 rad/s | 10.13 rad/s |

The outward-speed proxy projects the object's linear velocity relative to the palm capture point along the incoming direction; it is not a force or a direct measurement of a particular contact point's rebound. In the dropped run, first-100-ms peak grouped normal forces were 133 N for middle, 245 N for ring and 78 N for palm, with no thumb load in that window. The modeled magnitude depends on contact parameters and should not be treated as measured physical force. Contact force is transient; large normal force alone did not ensure retention.

The second failed final-set run (1702, case 0) last showed a loaded hand contact 114 ms after first contact. An earlier exploratory repeat of that case had substantial initial stable opposition and still fell, so the initial-opposition proxy is not a sufficient predictor. Both failed final-set runs had no detected floor contact before hand contact. The same seed/case with different outcomes demonstrates that further timing and first-contact-state controls are needed; zero recorded QP overruns does not prove all controller timing was identical.

This evidence motivates a controlled study of contact timing and finger closure, but it does **not** prove that high proximal speed, friction shortage, or inadequate opposition alone caused a drop. The next experiment should capture and replay identical first-contact state and pre-contact commands before varying one closure parameter; then compare the complete observation period, load, contact-point motion and floor events. Continue to report misses and early floor events rather than excluding them.

## Reproduce

```powershell
cd 'C:\Users\gaoqi\Documents\GitHub\MEAM5170-Final-Project'
$env:OPENBLAS_NUM_THREADS='1'
$env:MPLBACKEND='Agg'
& 'D:\test code\.venv\Scripts\python.exe' -B -m experiments.diagnose_box_drop --seeds 1701 1702 --cases 0 3 --profile normal --repeats 2 --output-dir results/my_box_drop_diagnosis
```

Each final trial directory contains digit loads, tangential contact diagnostics, proximal joint data, drop-monitor CSVs and English figures. No viewer or video is used. The `validation` directory contains the summary of an earlier exploratory pass with the same inputs and detailed data for its 1702/case-0/repeat-2 failure; `final` contains the repeated pass including planning/deadline summary counts. No machine learning is used.
