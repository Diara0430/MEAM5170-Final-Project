# Offline OSQP state and update ablation

## Method

For each captured rolling-MPC state, record the exact ordered candidate QPs and the primal warm start supplied by the unchanged planner. Replay each candidate in three conditions: a fresh OSQP workspace; a fresh workspace immediately updated with exactly the same QP data; and a workspace updated from the preceding candidate. All use default scaling and the checked-update prototype. Repeat with the recorded primal warm start and with zero warm start. These are offline QP replays: they do not measure contact retention, closed-loop catches, or execution deadlines.

The held-out set uses seeds 1801 and 1802, throw cases 0–3, normal and noisy observations: 16 simulated throws, 64 captured states, 448 candidate QPs per warm-start condition. These seeds are new, but case families are not. All 64 fresh recaptures reproduced the recorded planning result; in recorded-warm replay all 448 status codes reproduced capture and all 248 solved solutions were identical at recorded precision.

## Fresh versus updated workspace

| Held-out recorded-warm replay | Same-QP update | Previous-candidate workspace |
| --- | ---: | ---: |
| Candidate status matches | 448/448 | 448/448 |
| Solved candidate solutions compared | 248 | 248 |
| Solutions differing by more than 1e-6 | 1 | 1 |
| Maximum absolute solution difference | 2.34e-5 | 6.19e-5 |

With zero warm start, all 448 statuses also matched; 9 same-QP updates and 11 previous-candidate updates exceeded 1e-6 among 248 solved comparisons. Thus differences can appear even without history from a different QP; differences depend on warm-start conditions, but these data do not establish warm start as their sole cause. The known hard pilot (seed 1501, case 3, noisy) produced maximum differences 1.36e-3 for same-QP update and 5.04e-4 for previous-candidate reuse.

## Which update operation?

An additional diagnostic captured 16 states from seeds 1501 and 1801, cases 2–3, noisy observations: 112 candidate QPs; 58 had status solved in both compared runs. Each condition began with a new workspace containing the identical QP, applied the specified operation, reset rho and primal/dual state, and used the recorded primal warm start. These conditions overlap earlier and held-out work and are diagnostic, not independent validation.

| Operation with identical input data | Status differences (112) | Solved solutions differing >1e-6 (58) | Maximum difference |
| --- | ---: | ---: | ---: |
| Reset only | 0 | 0 | 0 |
| Matrix update only | 0 | 2 | 9.14e-4 |
| Vector update only | 0 | 2 | 6.47e-4 |
| Vector then matrix | 0 | 1 | 1.36e-3 |
| Matrix then vector | 0 | 2 | 6.47e-4 |

Even operations that write mathematically identical inputs can lead to different numerical results. This experiment does **not** isolate the specific internal scaling, factorization, stopping criterion or floating-point mechanism. Both vector-only and matrix-only updates show the effect, and no tested ordering justifies deployment. Numerical differences are not by themselves a measured catch failure. The standard controller still builds a fresh solver, and no machine learning is used.

## Reproduce

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONPATH='.'
python -B -m experiments.solver_state_ablation --seeds 1801 1802 --cases 0 1 2 3 --profiles normal noisy --output-dir results/my_solver_state
python -B -m experiments.solver_update_order --seeds 1501 1801 --cases 2 3 --profiles noisy --output-dir results/my_update_order
```

Both diagnostics rely on the isolated OSQP 1.1.3 private update interface for error checking. Before any live use, a supported update interface, numerical tolerances with physically justified effect on candidate selection, collision and joint-limit margins, and closed-loop timing/retention evaluations are needed.
