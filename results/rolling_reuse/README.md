# Experimental rolling MPC workspace reuse

## Question and method

The existing planner spends substantial time setting up OSQP in the earlier offline profile. This experiment keeps the default planner unchanged and tests a separate opt-in prototype. Within each planner call it reuses a workspace only when both sparse structures and solver options match. It updates all matrix and vector data, resets rho and warm starts, and discards the workspace after each outer call. The existing nonlinear collision, joint and candidate checks remain in force.

Two separate captures used the same seeds 1501 and 1502, throw cases 0–3, and normal and noisy observations. Each captured 64 real planner input states (16 runs × 4 states). Fresh and experimental solvers were then run offline on the same captured state. The trace instrumentation changes timing and these are **not real-time catch-rate or performance measurements**. No machine learning is used.

## Results

| Check | Capture 1 | Capture 2 |
| --- | ---: | ---: |
| Fresh replay matches captured plan and feasible count | 64/64 | 64/64 |
| Same final plan at absolute tolerance 1e-7 and same feasible count | 63/64 | 63/64 |
| Candidate agreement, including solution tolerance 1e-6 | 62/64 | 63/64 |
| Paired candidate QPs with identical input hash | 436/436 | 436/436 |
| Candidates with identical solver status | 436/436 | 436/436 |
| Candidates with identical acceptance by existing checks | 436/436 | 436/436 |

In capture 2, all 64 interception targets (time and position, tolerance 1e-7) match. The one different final plan differs by at most 8.67e-7 across its recorded components; this is a numerical discrepancy, not evidence of a different chosen interception point. Another state has a maximum candidate solution difference of 5.04e-4; that candidate was rejected by both implementations. In capture 1 an additional candidate exceeded 1e-6. Captures are repeated runs of the same conditions, not an independent validation set. CSV files retain the candidate residuals and iterations.

These observations are not proof of equivalence. OSQP matrix updates retain internal scaling, and the Python update interface does not reliably expose every low-level update error. Therefore the prototype is **not enabled in the live controller**. No speed or catch improvement is claimed. Do not use this prototype for real-time deployment.

## Reproduce

From the repository root, with the project's MuJoCo environment:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONPATH='.'
python -B -m experiments.rolling_reuse_audit --seeds 1501 1502 --cases 0 1 2 3 --profiles normal noisy --output-dir results/my_rolling_reuse
python -B -m unittest experiments.test_rolling_reuse experiments.test_rolling_profile experiments.test_reuse_calibration
```

Investigate update scaling and error reporting before any further attempt to enable reuse. Use held-out throws, boundary cases and closed-loop timing without diagnostic tracing to assess any future fix, and compare the full contact and retention outcomes against the unchanged controller.
