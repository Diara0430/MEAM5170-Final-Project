# MuJoCo contact-solver sensitivity after matched hold state — 2026-12-06

This is a **numerical-model sensitivity study**, not a new grip controller or a hardware result. The existing model uses MuJoCo 3.14.0, 2 ms steps and `noslip_iterations=0`. The [MuJoCo 3.14 modeling documentation](https://mujoco.readthedocs.io/en/3.14.0/modeling.html#noslip-solver) explains that NoSlip is a friction-only post-processing step which can suppress drift from the soft-constraint model; it can add computation, make inverse dynamics ill-defined, and sometimes be unstable for complex multi-contact systems. More iterations are not proof of greater physical realism or exact zero slip. See also the [MuJoCo XML option reference](https://mujoco.readthedocs.io/en/3.14.0/XMLreference.html#option).

Eight selected cuboid fixtures use seeds 21041, 21042, 21044 and 21045, cases 0 and 1, normal observation and the root project's idealized fixed decision clock. Each uses baseline (NoSlip=0), a baseline repeat, and post-contact alternatives with 1, 3, 5 and 20 NoSlip iterations. The solver setting is changed only **after the completed step at 300 ms after first contact**. Friction coefficients, robot model and hand-control code are not directly changed. After the switch, physics and contact forces differ and the unchanged closed-loop controller and its internal predictions may respond differently. This is therefore a coupled alternative-model continuation, not a frozen-control comparison.

Before switching, the recorded time, qpos, qvel, actuator activation, controls, qacc warmstart, generalized applied force and Cartesian applied force matched baseline exactly in all 48 retained branches (maximum recorded difference 0). First-contact qpos/qvel/act/ctrl also matched each capture to 1e-9. Not all MuJoCo solver caches, Python controller internal state, or OS/library state were recorded. Baseline and baseline-repeat digit, tangential and joint CSVs matched byte-for-byte for every fixture; the same checks matched across two independent fixed-clock batches. The second batch added NoSlip 1/3 after the first batch had tested 5/20. Its duplicate baseline files are not included; their cross-batch equality checks are in `analysis/cross_batch_baseline_checks.csv`.

| NoSlip iterations | Held / 8 | Qualified / 8 | Median paired drift change vs baseline | Lower / higher drift cases |
| ---: | ---: | ---: | ---: | ---: |
| 0 baseline | 8 | 7 | — | — |
| 1 | 8 | 7 | −0.270 mm | 5 / 3 |
| 3 | 8 | 7 | −0.457 mm | 6 / 2 |
| 5 | 8 | 7 | −0.544 mm | 6 / 2 |
| 20 | 8 | 7 | −1.067 mm | 7 / 1 |

The medians are of per-fixture paired differences, not the difference between group medians. All baseline fixtures were held, so this selected set cannot show rescue of a previously failed catch; the outcome counts are not population success rates. For seed 21042/case 1, baseline maximum drift was 21.62 mm and the 1/3/5/20 alternatives were 20.05/12.05/12.12/8.60 mm. The corresponding normal-force-weighted contact tangential-speed medians during 0.3–1.3 s were 9.106/8.652/6.130/6.948/1.783 mm/s. In another fixture, 21044/1, the 20-iteration setting increased drift from 5.51 to 5.88 mm. These are simulated contact metrics; changed contact points can switch identity and nonzero tangential motion does not alone establish real-hardware slip. Qualifying and hold counts were unchanged in this set.

## Limited step-timing benchmark

`benchmark_steps.py` reconstructs two saved hold snapshots with `mj_forward`, restores warmstart, copies the snapshot outside the timed section and times only one `mujoco.mj_step`. Per scenario and option, it uses 20 warmups and 200 measurements with randomized option order. For 21042/1 the observed medians for 0/1/3/5/20 iterations were 38.1/45.35/46.8/48.4/59.0 microseconds. For 21045/1 they were 45.1/49.6/50.8/52.0/61.2 microseconds. These values exclude controller, sensor, copying and end-to-end deadline costs; they depend on reconstructed solver state, machine load and contact set. They must not be interpreted as evidence that the complete controller meets 2 ms or 20 ms deadlines. Raw samples and p95 summaries are under `analysis/`.

## Reproduce and limitations

From the project root, use `python -B -m experiments.contact_solver_sensitivity --seeds 21041 21042 21044 21045 --cases 0 1 --noslip-values 1 3 5 20 --output-dir <new-dir>`, followed by `python -B -m experiments.analyze_contact_solver_sensitivity --input-dir <new-dir> --output-dir <new-dir>/analysis`. Use serial execution and single-thread BLAS. `plot_solver_sensitivity.py` and `benchmark_steps.py` recreate the English figure and limited microbenchmark for this archived data. The analyzer rejects unmatched/non-finite snapshot states, non-identical baseline repeats, inconsistent iteration metadata, timestamp mismatch and strict score mismatch. Six focused tests passed. All original project solver settings and default control remain unchanged; no machine learning was used.
