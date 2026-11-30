# Rolling MPC solver setup and sparse-pattern profile

## Question and method

The rolling planner audit in `results/contact_motion_planner` recorded frequent 20 ms deadline misses. This experiment profiles *which operations inside the base `CatchingMPC.solve`* consume time and checks whether candidate QP sparse structures repeat. It does not change the default controller, deadline, objective, bounds, candidate set, collision checks or solver. It does not introduce machine learning.

During real simulated launches, `experiments.rolling_profile` captures up to four input states per run at approximately 200 ms intervals, including a copied MuJoCo data object, observed object position/velocity, previous reference, candidate durations, planner settings and warm-start vector. The wrapper executes the original solver once and saves its selected-plan signature and feasible-candidate count. Copying data can add overhead to the surrounding online planner call and change its real deadline decision; online outcomes from this capture run are **not an uninstrumented performance benchmark**.

After all online runs finish, the exact captured base MPC inputs are solved offline three times each with the normal fresh OSQP setup. Each offline run resets the captured warm-start vector and checks that `qpos`, `qvel`, `ctrl` and `qacc_warmstart` of its captured MuJoCo input did not change. The returned plan signature (intercept time, position, orientation, initial position/velocity, both accelerations, speed/match fields) must match the captured base solver within absolute 1e-7, and feasible-candidate counts must agree. A mismatch is recorded and excluded from the timing summary, not silently treated as equivalent. This comparison does not separately verify every candidate rejection or every internal solver variable.

The offline timers are disjoint:

* `qp_setup`: `_setup_qp_solver`, including creation and setup of a fresh OSQP object. Conversion to sparse matrices occurs at the call site before this timer and is included in `other`.
* `qp_solve`: OSQP `solve` calls; `warm_start` is measured separately.
* `mj_forward`: direct MuJoCo `mj_forward` calls, including the existing nonlinear sampled-path checks.
* `other`: the base solve time minus these measurements, including matrix construction, other MuJoCo calls, Python loops, checks and instrumentation overhead. It is not one isolated function.

Timing wrappers add overhead, repeat order is fixed and machine/OS load varies. These measurements are useful for locating a candidate bottleneck, not a hardware real-time guarantee. Four snapshots from a launch and three repetitions of each snapshot are correlated, not independent trials. Captured states and planner objects are retained in memory during the run, not archived; a rerun captures new states and may differ because of real deadlines.

## Independent timing sample

Pilot: seed 1480 case 0 normal. Independent sample: seeds 1481 and 1482, cases 0–3, normal and noisy observations: eight physical launches, 16 launch/profile runs, 64 captured states and 192 offline solves. All 192 matched the captured selected-plan signature and feasible-candidate count. Every instrumented online capture run happened to apply a plan, but instrumentation and this small selected sample prevent treating that as an end-to-end success rate.

| Component | Mean per offline solve | Median | P90 |
| --- | ---: | ---: | ---: |
| Full base MPC solve | 22.19 ms | 22.64 ms | 27.57 ms |
| OSQP setup | 14.73 ms | 15.69 ms | 17.77 ms |
| OSQP solve | 1.75 ms | 1.75 ms | 2.60 ms |
| Warm start | 0.024 ms | 0.022 ms | 0.028 ms |
| MuJoCo `mj_forward` | 0.55 ms | 0.56 ms | 0.85 ms |
| Other | 5.13 ms | 5.06 ms | 6.86 ms |

OSQP setup accounts for approximately **66% of the total measured time when summing all matched repeats**, or 14.73/22.19 of the mean. Component medians are not additive. There were seven setup calls in 186/192 solves and five in 6/192; direct nonlinear `mj_forward` calls varied with candidate feasibility. Timing is for instrumented offline solves and excludes the outer rolling policy, camera and communication; it must not be compared directly as a real-time certification or as an expected production speedup.

![Offline solver profile](timing/summary.png)

## Sparse structure probe

A separate sample uses seed 1483, cases 0 and 1, both observation profiles: two physical launches, four launch/profile runs and 16 captured states. The base planner was solved again offline and all 112 QP setups belonged to runs whose final selected-plan signature and feasible-candidate count matched. Within **each** captured state, the seven QPs had the same recorded `P` and `A` CSC shapes/index structure: 16 first occurrences and 96 repeated-pattern occurrences. Their combined `P`, `A`, and linear objective `q` **numeric values were never byte-identical within a state** (0/96 repeats); bound arrays were not part of the numeric identity hash. SHA-256 includes array shape, dtype and bytes. This is a limited sample, not proof that every future rolling state or solver configuration has the same structure.

The result suggests a potential workspace that updates matrix values and constraints without rebuilding sparsity, but it is **not safe to assume equivalence**. Earlier `results/reuse_calibration` and `results/solver_snapshot_audit` documented that OSQP internal state can change acceptance even when matrices match; resetting rho fixed those recorded cases but was not a general equivalence proof. Reusing with changing matrices can introduce additional scaling and numerical differences. No reusable solver is enabled or performance gain claimed by this study.

`timing/runs.csv`, `timing/profiles.csv` and `timing/summary.csv` retain all online capture outcomes and offline timing/match flags. `patterns/runs.csv` and `patterns/patterns.csv` contain sparse-structure and matrix/objective hashes for every candidate, including per-state repeat flags and selected-plan match status.

## Reproduce

From the repository root in the existing Python environment:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python -m experiments.rolling_profile --seeds 1481 1482 --cases 0 1 2 3 --profiles normal noisy --repeats 3 --output-dir runs/rolling_profile
python -m experiments.rolling_pattern_probe --seeds 1483 --cases 0 1 --profiles normal noisy --output-dir runs/rolling_patterns
python -m unittest experiments.test_rolling_profile
```

The next step is an **opt-in**, single-owner rolling solver prototype with updated values and explicitly reset solver state, followed by candidate-by-candidate status/residual and nonlinear-check comparison on fresh saved states. Measure both output equivalence and uninstrumented end-to-end deadline behavior; reject the optimization if discrepancies occur. Independently continue measuring retention and slip, because faster planning alone does not solve grasp stability.
