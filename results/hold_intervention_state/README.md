# Intervention-state audit for post-catch palm rotation

This audit reruns the full catching loop in three policies, capturing inspectable numeric state immediately before the first arm command that could use the selected post-catch trajectory. It follows the cases in `results/hold_failure_pilot`. The hand controller has already run its command for that step, and the data is captured before the arm tracker command. Active then receives the selected arm reference; shadow and shadow-repeat continue with the original reference. The simulation uses fixed deadline timing and simulator contact state. No machine learning is used.

The capture includes qpos, qvel, actuator activation and control, qacc warmstart, applied generalized and Cartesian forces, time, numeric/array attributes of the arm tracker and hand controller, numeric support-controller attributes, and the set of loaded finger groups. It covers 86 named fields in these runs. Nested objects, the original reference object, all MuJoCo solver caches, external library state, and every possible Python controller value are not fully serialized. The arrays are compared from independent deterministic reruns; no serialized state is restored. Equality of these fields is stronger evidence of a matched intervention point, but does not prove complete internal-state equivalence.

## Results

| Case | Intervention | Recorded fields equal in active and shadow | Shadow held | Active held | Shadow / active max drift |
| --- | --- | --- | ---: | ---: | ---: |
| Seed 1306, rock 6 | Palm y −10° at 802 ms post-step | 86/86 | 0 | 1 | 5.912 / 5.912 mm |
| Seed 1305, box 0 | Palm x +10° at 602 ms post-step | 86/86 | 0 | 0 | 30.309 / 43.162 mm |

All 86 fields also match the repeat-shadow run in each case. The selection time written by the original experiment denotes the 800/600 ms step start. The first arm command receives the plan at the next 802/602 ms post-step time. qpos, qvel, ctrl, qacc_warmstart and the loaded-group set match exactly, as do the captured numerical hand and tracker fields.

In the rock case, the previously recorded detailed force trace shows that the shadow's fingers were not in raw contact for four consecutive 2 ms samples at 1056–1062 ms, and once again at 1162 ms. Active had no such gap during the scoring window. Both branches retained palm load and neither touched the floor; both had the same maximum center drift under the current scorer. The active branch's middle-finger normal load rose after intervention, while the shadow load fell and briefly reached zero. This observation is compatible with a changed support distribution. It does not prove material slip was prevented or establish that this rotation generalizes.

![Finger and palm contact around the intervention](rock_contact_comparison.png)

In the box case both branches failed the held criterion. Active rotation increased maximum palm-frame displacement from 30.309 to 43.162 mm. These examples demonstrate that a scored orientation can affect contact in different ways; they do not estimate overall efficacy. The full comparison and numerical arrays are archived for inspection. The force traces in the figure come from the earlier independently rerun `results/hold_failure_pilot/trace1306`, not from the state-capture rerun.

## Remaining work

- Restore or deterministically replay full simulator and relevant Python controller state into separate no-tilt, fixed-angle and scored-angle continuations; explicitly verify all state used by the simulator and feedback controllers.
- Add contact-point positions, force directions, tangential relative motion and object rotation around the intervention. Separate threshold-induced scoring changes from floor contact and physical loss.
- Repeat on newly selected failure and near-failure conditions and independent held-out seeds. Include no-selection cases.
- Model tactile delay, pose uncertainty and friction uncertainty; measure LP and IK runtime under actual deadline enforcement.
- Compare against bounded finger-force/contact-support adjustments under the same limits and include the full duration of the catch.
- Validate performance before adopting any policy as the project default. Prepare visual replays and English result figures for the final report.

## Reproduce

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python -B -m experiments.hold_intervention_state --seed 1306 --case 6 --shape rock --output-dir runs/intervention_1306
python -B -m experiments.hold_intervention_state --seed 1305 --case 0 --shape box --output-dir runs/intervention_1305
python -B -m experiments.plot_intervention_state --input-dir results/hold_failure_pilot/trace1306 --output runs/intervention_1306/contact.png
```

The experiment ran against the current local working tree, including existing uncommitted changes. Fixed timing assumes that the candidate computation meets deadlines and does not demonstrate real-time execution.
