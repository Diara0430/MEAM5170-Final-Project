# Contact-point motion during post-catch palm rotation

## Method

The existing closed-loop hold-failure experiment was rerun for seed 1306 rock case 6 and seed 1305 box case 0, using shadow, active tilt and shadow-repeat policies. All six reruns reproduced the earlier acceptance, held/qualified result, first-contact time, maximum drift, arm peaks, margin, force fraction, selection and applied-step count exactly at recorded precision. Conditions were selected from previously observed contrasting results and are not independent holdout trials.

At 10 ms intervals the experiment records the completed-step force and velocity for all loaded contacts, the force-weighted tangential relative-speed estimate for each finger group, and each loaded contact point's position in object-body coordinates. It also records the object orientation relative to the palm every 2 ms, referenced to the orientation 300 ms after first contact. The motion and point timestamps refer to the start of the physics step; the rotation and digit frame timestamps refer to the end, 2 ms later. Window summaries compensate for that offset.

A loaded point has simulated normal force >= 0.02 N. The window speed median is the median across loaded 10 ms samples of the per-step, normal-force-weighted middle-finger tangential speed. Contact positions are **solver point** coordinates, and the reported z median is across detected points, not a tracked material point. Points can appear, disappear or migrate, and multiple points per step can contribute. The maximum rotation is a palm-relative orientation difference from the 300 ms reference, not a measurement of contact slip. As discussed in [Quantitative motion detection of in-hand objects](https://journals.sagepub.com/doi/10.1177/1729881419846336), separating object motion at the finger interface requires appropriate motion sensing. Here simulator Jacobians and ideal contact forces are used, so the diagnostic does not establish physical slip, friction shortage, sensor performance or real-world safety.

## Observations

| Condition and time after first contact | Shadow | Active tilt |
| --- | --- | --- |
| Rock 1306/6, 1200–1600 ms | Middle loaded in 29/40 samples; speed median 0.17 mm/s | Middle loaded in 40/40 samples; speed median 6.12 mm/s |
| Rock 1306/6, same window | Object-frame contact z median +3.12 mm | Object-frame contact z median −5.53 mm |
| Box 1305/0, 800–1050 ms | Middle speed median 9.75 mm/s; max relative rotation 22.86° | Middle speed median 23.34 mm/s; max relative rotation 28.35° |
| Box 1305/0, 1200–1600 ms | Middle loaded in 40/40 samples | Middle loaded in 3/40 samples |

Rock case selection is at 800 ms step-start; box case selection is at 600 ms step-start. The force-weighted velocities and contact-point distributions change after the intervention, but the z medians can reflect changes in the number and identity of solver points. They do not prove that a fixed material point slid by the difference. In rock, shadow was scored failed because of short raw finger-contact gaps, while active was scored held. Neither touched the floor and both had 5.912 mm maximum scoring drift. At 10 ms sampling the 8 ms and 2 ms finger gaps can be missed; the earlier 2 ms traces in `results/hold_failure_pilot/trace1306` establish their timestamps. Rock's maximum palm-relative rotation over the entire recorded hold was 44.34° in both branches, and the peak occurred outside the window comparison above.

For box, both branches failed the current held criterion. Active rotation increased maximum scorer drift from 30.309 mm to 43.162 mm. During 800–1050 ms, the active median tangential relative speed and maximum relative rotation were higher in this run. This correlation does not identify why the intervention worsened the result. The peak in 1200–1600 ms uses only three loaded middle samples in active and must not be interpreted as a well-sampled estimate.

The current 10 ms contact records describe individual solver points independently, with no point identity tracking across time. The next experiment should evaluate tangential force and material-relative displacement at matched contact patches or use a validated tactile/pose estimate, and compare the same scoring-selected motion, fixed motion and no motion from the same complete intervention state. Include new held-out failure cases, latency, and actual measured control deadlines. No machine learning was used.

## Reproduce

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python -B -m experiments.hold_contact_motion_trace --seed 1306 --shapes rock --cases 6 --output-dir runs/contact_motion1306
python -B -m experiments.hold_contact_motion_trace --seed 1305 --shapes box --cases 0 --output-dir runs/contact_motion1305
python -B -m experiments.analyze_hold_contact_motion --inputs runs/contact_motion1306 runs/contact_motion1305 --output runs/contact_motion_summary.csv
python -B -m unittest experiments.test_hold_contact_motion
```

The controller and experiment use the current local working tree, which also contains uncommitted work. Fixed deadline timing does not establish real-time feasibility. Raw per-policy frames, contact points, group-motion CSVs, trial outcomes and the derived window table are archived.
