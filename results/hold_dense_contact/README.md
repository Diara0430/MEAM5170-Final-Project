# Dense contact-relative motion around wrist adjustment

## Method

The existing closed-loop post-catch orientation experiment was rerun for rock 1306/6, box 1305/0, box 1309/7, and box 1304/7. These conditions were selected using prior failure outcomes and are not a held-out sample. Each condition has shadow, active and shadow-repeat runs. All 12 reruns matched the prior archived acceptance, held, qualification, first contact, displacement, arm peaks, joint margin, force fraction, selected angle and applied-step count at recorded precision.

Contact dynamics and contact points are recorded every 2 ms instead of every 10 ms. For each loaded solver point the local tangential relative velocity is computed using the object and contacting link Jacobians and the generalized velocity at the start of the step. Completed-step forces weight the magnitude across a finger group. A point is considered loaded at 0.02 N. The force-weighted mean speed is integrated only across loaded steps in each window. The resulting millimeter value is a **contact-weighted tangential-motion integral**, not the displacement of a tracked material point. The contact set and weighting can change every step; unloaded periods do not contribute. Sample counts and loaded counts are always recorded.

The force ratio is the existing diagnostic `||Ft||/(mu*Fn)`, recorded only for points with at least 0.1 N normal load, and the maximum eligible point ratio is reported for each step. It is a solver-derived proxy, not a validated slip detector or full contact-wrench margin. Contact geometry, friction and force use ideal simulation state. The 2 ms step-start force/velocity timestamps differ from post-step frame timestamps by one step. These quantities are not calibrated real sensors. No machine learning was used.

Windows are anchored to the step-start selection time and include 200 ms before selection, the first 200 ms after selection, and 200–600 ms after selection. If no action is selected, no selection-anchored window is fabricated and the branch remains in `coverage.csv`. The sample at selection precedes the first new arm command by one physics step.

## Results

| Case | Shadow held | Active held | Active selection |
| --- | ---: | ---: | --- |
| Rock 1306/6 | 0 | 1 | 800 ms |
| Box 1305/0 | 0 | 0 | 600 ms |
| Box 1309/7 | 0 | 0 | 600 ms |
| Box 1304/7 | 0 | 0 | None |

Box 1304/7 reached floor contact before an eligible intervention; the last recorded contact-motion sample was 564 ms after first contact. Its absence from the selection-window table is not a zero-motion result. In the rock case, the held change comes from the strict raw finger-contact rule. Neither branch reached the floor or exceeded the drift limit.

For the middle finger 200–600 ms after selection:

| Case | Shadow loaded steps / 200 | Active loaded steps / 200 | Shadow / active contact-weighted motion integral |
| --- | ---: | ---: | ---: |
| Rock 1306/6 | 147 | 199 | 0.328 / 1.097 mm |
| Box 1305/0 | 200 | 200 | 4.202 / 8.123 mm |
| Box 1309/7 | 156 | 163 | 4.836 / 9.776 mm |

![Middle-finger contact motion](middle_motion.png)

All three selected trials show higher active tangential-motion integrals in this window. This does not establish that any particular material point slipped by those values, since contact points and force weighting vary. For rock 1306/6, the active branch also had many more loaded middle-finger steps, which changes the amount of time contributing to the integral. Its median loaded-step speeds were 0.245 and 1.720 mm/s for shadow and active respectively. Both box cases failed the held score with and without the action; active maximum palm-frame drift was 43.162 vs 30.309 mm for 1305/0 and 40.464 vs 36.163 mm for 1309/7. No universal claim follows from these selected cases.

In rock 1306/6, the friction proxy was available on 22 shadow and 171 active middle-finger steps in the later window, of which 22 and 54 respectively had a proxy >=0.9. Different coverage prevents interpreting these counts as a direct rate comparison without their denominators. `windows.csv` retains every group's coverage, loaded count, median speed, integrated metric and eligible ratio count. `coverage.csv` retains non-selected and repeat branches. Raw 2 ms trajectories, points, trial summaries and pose frames are archived per condition.

Next, maintain persistent material anchors or compare relative motion of specified object and finger material coordinates over well-defined contact intervals. Test a baseline that reacts to measured contact forces, and include new held-out throws, different materials, latency and measured deadlines. A score based solely on static gravity and the selected force caps should not be promoted from this evidence.

## Reproduce

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python -B -m experiments.hold_contact_dense_trace --seed 1306 --shapes rock --cases 6 --output-dir runs/dense1306
python -B -m experiments.hold_contact_dense_trace --seed 1305 --shapes box --cases 0 --output-dir runs/dense1305
python -B -m experiments.hold_contact_dense_trace --seed 1309 --shapes box --cases 7 --output-dir runs/dense1309
python -B -m experiments.hold_contact_dense_trace --seed 1304 --shapes box --cases 7 --output-dir runs/dense1304
python -B -m experiments.analyze_dense_contact --inputs runs/dense1306 runs/dense1305 runs/dense1309 runs/dense1304 --output-dir runs/dense_analysis
python -B -m experiments.plot_dense_contact --input runs/dense_analysis/windows.csv --output runs/dense_analysis/middle_motion.png
python -B -m unittest experiments.test_dense_contact
```

The experiment uses the current local working tree and fixed deadline timing. Heavier observation can affect timing in a real-time run, so these results do not demonstrate real-time feasibility.
