# Bounded contact-phase feedback for proximal fingers

## Controller and comparison

This opt-in experiment starts from the nominal `ProximalCushionClosure`. For the middle and ring near-palm joints (5 and 9), if that finger was loaded in the **previous completed physics step**, stable opposing support is not detected, and closing elapsed time is within 180 ms, a per-finger phase rate transitions toward 50%. The other finger's phase stays independent. Recovery begins as opposition is detected or the delay budget approaches 40 ms; the cumulative phase lag is bounded at 40 ms. Finger targets and the index/thumb controllers retain their nominal goals. This is an altered reference trajectory, **not** a hard joint speed, torque or contact-force limit.

The inherited support signal uses ideal MuJoCo contact forces and a simulated object-center geometry proxy (two loaded groups on opposite sides with opposing normals sustained for 6 ms). It is not a real sensor pipeline, a proof of force closure or a hardware-safe controller. Phase acceleration is computed for the reference but no full actuator rate, real-time deadline or safety certification is made. The shadow policy updates its detection and internal phase but does not change references; original repeat is a second normal replay.

For each captured run, planner decisions, overruns and actuator commands are replayed through first hand contact. At that point `qpos`, `qvel`, `act` and `ctrl` match the capture within 1e-9; all 64 branches across the two sets recorded zero difference. This does not verify every MuJoCo solver-internal state or Python controller variable. After contact, closed-loop arm and hand controllers run with live deadlines, which may differ; branch order rotates. Original repeat and shadow measure limited repeatability but cannot exclude all timing confounds.

## Results

Two sets use 1901/1902 and 2001/2002 respectively, cases 0 and 3 and normal/noisy observation profiles. Each has eight accepted and contacted captures. Profiles reuse physical throws, and the cases share launch families. The second set uses new random seeds, not new object geometries. All counts are conditional on accepted contact and are not project-wide success rates.

| Policy | First set held / 8 | Second set held / 8 | First-set gains / losses vs original | Second-set gains / losses |
| --- | ---: | ---: | ---: | ---: |
| Original | 6 | 6 | — | — |
| Original repeat | 6 | 6 | 0 / 0 | 0 / 0 |
| Shadow | 6 | 6 | 0 / 0 | 0 / 0 |
| Active phase feedback | 4 | 6 | 0 / 2 | 0 / 0 |

Active feedback gated and changed at least one reference in all 16 matched captures; shadow never changed a reference. Maximum recorded phase lag was 40.0 ms in the first set and 37.5 ms in the second. The first set's two losses are 1901/case 3/noisy and 1902/case 0/normal: the original held in both, while active first lacked raw finger contact at the start of the 300 ms hold check and later contacted the floor. Their altered trajectories had short observation windows after 300 ms, so their opposition fractions must not be directly compared with a full retained 300–800 ms window. Early altered closure and changed object dynamics are associated with these outcomes; the logged data do not prove a single causal contact mechanism.

Median active-minus-original change in the 80–200 ms outward-relative-speed proxy was -0.0052 m/s in the first set and -0.0025 m/s in the second. Median change in peak actual proximal speed was -0.064 and -0.004 rad/s respectively. These small-sample figures are not coefficients of restitution, demonstrated physical impact reductions or a calibrated force measurement. No direct tangential slip velocity was added in this experiment; the contact CSV friction ratios are only simulated diagnostic ratios.

**Do not enable this variant by default.** The observed losses and absence of rescued holds do not support deployment. Earlier torque-capping work also found gains and losses; this new phase-based mechanism is a different experiment, not a demonstrated fix. To understand the regressions, next analyze the first 300 ms in matched original/active states: digit-specific contact duration, actual proximal joint speed/torque, contact-point tangential motion and relative object motion, including the last supporting contact. Assess whether the phase lag removes necessary support before considering another gate or recovery design.

## Reproduce

```powershell
cd 'C:\Users\gaoqi\Documents\GitHub\MEAM5170-Final-Project'
$env:OPENBLAS_NUM_THREADS='1'
& 'D:\test code\.venv\Scripts\python.exe' -B -m experiments.matched_contact_phase --seeds 1901 1902 --cases 0 3 --profiles normal noisy --output-dir results/my_contact_phase
& 'D:\test code\.venv\Scripts\python.exe' -B -m experiments.analyze_contact_phase --input results/my_contact_phase/trials.csv --output-dir results/my_contact_phase/analysis
```

`trials.csv` retains capture eligibility, all branches, delay, deadlines, force and hold outcomes; `contacts.csv` records 10 ms samples plus contact-state changes. No viewer, video, or machine learning is used.
