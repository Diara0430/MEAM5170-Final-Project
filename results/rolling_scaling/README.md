# OSQP scaling ablation for rolling MPC

## Question

Does OSQP's internal scaling contribute to the difference between a fresh workspace and the experimental same-sparsity reuse? Each captured state was replayed offline four times: fresh and reused workspaces, both with default scaling, and both with scaling disabled. Candidate QP data, statuses, residuals, accepted candidates and plans are logged. The instrumented run is not a real-time timing or catch-rate evaluation. No machine learning is involved.

## Results

The pilot replays the known challenging case (seed 1501, case 3, noisy, four states). The held-out set uses seeds 1601 and 1602, cases 0–3, normal and noisy observations: 16 throws, 64 states, 445 paired candidate QPs per setting. Seeds are new, but the evaluated case families are the same as the earlier study.

| Held-out diagnostic | Default scaling | Scaling disabled |
| --- | ---: | ---: |
| Same fresh/reuse QP hash | 445/445 | 445/445 |
| Same fresh/reuse status and acceptance | 445/445 | 445/445 |
| States with candidate solutions matching within 1e-6 | 64/64 | 64/64 |
| States with final plan matching within 1e-7 and same feasible count | 63/64 | 64/64 |
| Largest fresh/reuse difference for two solved candidates | 5.01e-7 | 0 |
| Mean iterations per fresh candidate | 305.84 | 689.78 |

In the known pilot case, the maximum fresh/reuse solution difference fell from 5.04e-4 to zero when scaling was disabled. This supports scaling as a contributor **in these observations**, not as a proven sole cause. Zero differences here do not prove equivalence under other throws or numerical configurations.

## Why disabling scaling is not the fix

Comparing the **fresh** solver between settings on held-out candidates, 71/445 status codes changed and four candidate acceptance decisions changed. The feasible candidate count changed in 3/64 states. The status changes include 41 from primal infeasible to primal infeasible inaccurate and 26 from primal infeasible to maximum iterations reached. Disabling scaling increased mean fresh-solver iterations by about 126%, from 305.84 to 689.78. Strict full-plan equality at 1e-7 held in only 3/64 states; most of those differences can be numerical and should not all be interpreted as different interception targets.

Status codes are OSQP's: 1 solved, 2 solved inaccurate, 3 primal infeasible, 4 primal infeasible inaccurate, 7 maximum iterations reached. The existing controller accepts status 1 only; a status change can therefore alter its candidate decisions. Reuse remains experimental and scaling remains enabled in the default controller.

## Reproduction

From the project root in the configured Python environment:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONPATH='.'
python -B -m experiments.rolling_scaling_ablation --seeds 1501 --cases 3 --profiles noisy --output-dir results/my_scaling_pilot
python -B -m experiments.rolling_scaling_ablation --seeds 1601 1602 --cases 0 1 2 3 --profiles normal noisy --output-dir results/my_scaling_heldout
```

Next, investigate a safe solver interface that explicitly detects matrix-update failures and maintains appropriate scaling, then rerun candidate-level and closed-loop tests with further held-out trajectories before benchmarking uninstrumented real-time performance. The present ablation does not establish real-time feasibility or improved catching.
