# Live hand-feedback post-catch tilt pilot

## Method

The experiment keeps the existing full catch simulation, hand closure and contact observation running. At 400, 600 and 800 ms after first contact, an ideal simulated contact snapshot is checked using the exploratory support and relative-velocity gate from `hold_tilt_shadow`. The current snapshot is passed to `hold_feasible_select.choose`, which ranks static gravity-wrench scores and checks palm IK, reference joint limits, speed, acceleration and sampled self/floor collision. When a candidate is selected, the active branch sends its joint trajectory through the existing `DeadlineArmFilter`. The normal hand controller continues to command and observe contact throughout the simulation. The shadow and shadow-repeat branches compute the same candidates but keep the original arm reference.

Three full simulations are run per condition. Fixed timing is used, with identical seed and launch; the shadow and shadow-repeat branches have exactly matching recorded outcome and diagnostics in all 16 conditions. Active and shadow have the same recorded first-contact time in this sample. Complete simulator and Python controller state at intervention is not captured and checked, so this is a same-launch comparison, not a proven exact-state branch. Selection uses current snapshot contact forces and geometry from the simulator. There is no machine learning.

The optimizer is executed synchronously in the simulated callback, but fixed timing assumes that work meets all control deadlines. LP and IK runtime and actual sensing, communication delay, contact occlusion and torque tracking feasibility are not accounted for. Path collision uses only 41 reference samples and excludes the held object. These simulations do not establish real-time or physical safety. The live hand controller continues to use simulation feedback.

## Results

Seeds 2311 and 2312, cases 0, 1, 4, 7, box and rock, normal observation. Shapes share launch recipes; these are 16 correlated shape-launch conditions, not 16 independent physical experiments. All initial shadow and active runs were already held under the existing strict score. All 16 active branches selected and applied a tilt at 400–800 ms; none gained or lost held status against shadow. The existing qualified score agrees between active and shadow in every condition. In seed 2311 the rock case 1 was held but had contact-phase acceleration greater than the project threshold in both branches. The analogous seed 2312 rock case 7 also failed qualification in both.

| Seed | Conditions | Shadow held | Active held | Active larger / smaller peak drift | Median active minus shadow drift |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2311 | 8 | 8 | 8 | 8 / 0 | +0.375 mm |
| 2312 | 8 | 8 | 8 | 7 / 1 | +0.476 mm |

Drift is the original scorer's maximum object-center displacement in the palm frame after the 300 ms reference, across the full catch. It is not a direct measure of contact-surface slip. The largest increase in this sample is 7.524 mm in seed 2312 box case 4. Both variants held that object. An increase in maximum drift does not by itself establish a future drop. These small selected samples do not establish success rates or improvements for different throws or shapes.

Each `trials.csv` includes acceptance, held and qualification, first-contact timestamp, full-catch drift and arm peaks, gate attempts, chosen angles, duration and number of active command steps. Selection is not promoted to the default controller. The result points to a mismatch between static gravity capacity and dynamic contact preservation that should be investigated with contact history and paired full-state interventions.

## Reproduce

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python -B -m experiments.hold_live_pilot --seed 2311 --output-dir runs/hold_live_2311
python -B -m experiments.hold_live_pilot --seed 2312 --output-dir runs/hold_live_2312
```

The pilot was run against the current working tree, including existing uncommitted changes in the catch and controller files. Fixed timing is a reproducibility assumption, not a deadline measurement.

## Remaining experiments

1. Capture and restore the complete relevant simulator and Python controller state before the intervention, and compare live no-tilt, fixed tilt and selected tilt branches from that state. Check controller internal state and actual commanded/observed joint paths.
2. Include failing and near-slip captures with sufficient observation coverage. Record finger and palm normal/tangential forces, object position and orientation before, during and after the maneuver. Label floor contact, slip indicators and friction saturation separately.
3. Add online computation timing, latency, sensor noise, occlusion and imperfect friction estimates, then evaluate with measured deadlines rather than only fixed timing.
4. Evaluate independent launch seeds and wider variation in shape, mass, friction, spin and wind. Separate development and held-out sets and report all ineligible or unplanned trials.
5. Compare no tilt, fixed tilt, scored tilt and a non-rotating contact-force or finger adjustment baseline under the same limits. Report retention, drift, rotation, loss of contact, impact force, seven-axis speed, acceleration, torque and collision constraints.
6. Integrate a final controller only if these comparisons show a repeatable net benefit, then prepare a reproducible visual demonstration, English figures, project README and course report.
