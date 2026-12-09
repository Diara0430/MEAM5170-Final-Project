# Fixed-command-period timestep diagnostic (2026-12-06)

## Question and setup

Does changing the MuJoCo physics timestep change the holding trajectory when the commanded input is updated at the same rate? We record four existing box-catching conditions (seeds 21042 and 21045, cases 0 and 1) with the existing controller and a 2 ms timestep. At 300 ms after first contact, we copy the complete in-memory MuJoCo data and record the next 2 seconds of actuator commands and applied forces. We replay those recorded inputs from the same snapshot using 2, 1 and 0.5 ms physics steps, holding each input for 2 ms. This does not use learning.

The original 2 ms capture held the box in all four cases, with 3/4 classified qualified by the original whole-run criteria. Every 2 ms replay reproduced its recorded qpos and qvel exactly at the common sample times. Across all 12 replay branches, no floor contact or physics-substep without finger contact was observed during the recorded 2-second window. This is a replay contact diagnostic, not a re-evaluation of the full-run held or qualified flags.

| Seed / case | Maximum drift 2 ms | 1 ms | 0.5 ms | Post-snapshot peak arm acceleration 2 / 1 / 0.5 ms (rad/s²) |
|---|---:|---:|---:|---:|
| 21042 / 0 | 10.93 mm | 10.80 mm | 10.93 mm | 2.47 / 3.85 / 6.12 |
| 21042 / 1 | 21.62 mm | 13.64 mm | 10.37 mm | 2.81 / 4.62 / 8.22 |
| 21045 / 0 | 5.52 mm | 5.82 mm | 6.04 mm | 1.34 / 2.31 / 3.69 |
| 21045 / 1 | 18.28 mm | 7.75 mm | 7.22 mm | 2.26 / 3.62 / 7.03 |

Maximum drift is the maximum Euclidean change in object position relative to the palm frame from the snapshot. Peak acceleration is the maximum absolute finite difference of any of the seven arm joint velocities divided by the physics timestep, during this 2-second window only. It excludes impact and earlier motion. Contact impulses and the measurement interval can make such instantaneous peak estimates timestep-sensitive; do not interpret this as proof that finer timesteps make the physical arm more dangerous. These few cases do not establish convergence or performance across the launch distribution.

## Important limits

- This is **open-loop replay** of the post-contact holding period. The controller does not recompute actions or observe the changed trajectory. It is not a full closed-loop comparison or evidence that a new timestep improves catches.
- Contact membership is sampled after each physics step, so temporal resolution differs between the branches. The raw no-finger-contact count is not the official held criterion.
- The original full-run held/qualified columns refer only to the original capture, not to alternate-step replays. The force model, solver and controller remain unchanged; only the physics step is varied during replay.
- Full MuJoCo data are copied in memory before each replay. `recorded_tape.npz` contains selected state and command arrays for inspection but is not by itself a complete restart checkpoint; rerun the script to regenerate the full snapshot.
- `physics_step_median_us` and `physics_step_p95_us` measure only individual calls to `mj_step` on this machine. They exclude controller computation and are not real-time or hardware claims.

## Reproduction

From the repository root with its existing Python environment:

```powershell
$env:PYTHONPATH = (Get-Location).Path
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python experiments/fixed_cadence_replay.py --seeds 21042 21045 --cases 0 1 --output-dir runs/fixed_cadence_replay_new
python experiments/plot_fixed_cadence_replay.py runs/fixed_cadence_replay_new
```

The output directory must not already exist. The experiment stops if the original-step replay fails its qpos/qvel reproduction check. `summary.csv` holds branch-level values, `captures.csv` the original eligibility, and each condition directory contains the recorded commands, original score, and common-2-ms replay traces. The plot uses cumulative maximum drift, so its curves cannot decrease.

## Next experiment

Run a genuinely closed-loop multi-timestep comparison with the controller explicitly scheduled every 2 ms, sensors sampled consistently, and physics substeps between updates. Include impact and holding, use paired launch conditions, and compare integrated contact impulse and time-windowed velocities alongside instantaneous acceleration. Only then evaluate whether controller outcomes remain robust; do not select a timestep solely from the open-loop drift shown here.
