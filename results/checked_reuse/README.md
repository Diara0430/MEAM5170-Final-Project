# Checked experimental OSQP workspace update

## Finding

On the locally installed OSQP 1.1.3, `OSQP.update()` does not propagate the return code from its low-level matrix update. A direct diagnostic with a non-convex matrix returned error code 1; the old workspace could still report `solved` afterward despite having been modified. This is a reason to discard that workspace, not a valid result for the requested QP.

The separate `CheckedWorkspace` prototype checks low-level vector and matrix return codes and the reset warm-start return code. On a failed update or reset, it discards the workspace and attempts a completely fresh setup using the current QP; if fresh setup fails, the exception propagates and no solver remains cached. It uses the private OSQP interface only when the installed version is exactly 1.1.3, falling back to fresh setup for other versions. This is an offline experimental prototype; the regular controller is unchanged.

Tests include a deliberately injected failure after modifying the cached workspace, a real failed non-convex update followed by failed fresh setup, invalid bounds, successful update, and an unrecognized OSQP version. Successful fallback is checked against the intended QP solution. The private interface is not a stable public contract, and bypasses OSQP's derivative cache; this prototype must not be used for derivative APIs or deployed as-is. It does not add error checking to other parts of the planner, including its later warm start.

## Offline replay

Fresh and checked-reuse solvers used default scaling on identical captured states. The held-out conditions were seeds 1701 and 1702, throw cases 0–3, normal/noisy observations: 16 runs, 64 states, 440 candidate QPs. These are new seeds in previously used case families.

| Metric | Held-out result |
| --- | ---: |
| Fresh replay matching captured plan and feasible count | 64/64 states |
| Same final plan at 1e-7 and feasible count | 64/64 states |
| Identical QP inputs, status and acceptance | 440/440 candidates |
| States with all solved candidate solutions within 1e-6 | 61/64 |
| Maximum candidate solution difference | 3.39e-4 |
| Checked workspace hits / update-error fallbacks | 376 / 0 |

In a separate four-state known difficult pilot, solution differences reached 5.04e-4 despite identical statuses and candidate acceptance. Thus detecting update failure addresses a safety failure mode, **not** the earlier numerical equivalence problem. Zero fallbacks in normal samples does not validate recovery from every possible OSQP failure. Replays have instrumentation overhead and are not real-time timing, physical catch-rate, or retention tests. Reuse remains disabled by default.

## Reproduce

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONPATH='.'
python -B -m experiments.test_checked_reuse
python -B -m experiments.rolling_reuse_audit --checked --seeds 1701 1702 --cases 0 1 2 3 --profiles normal noisy --output-dir results/my_checked_reuse
```

Next investigate the numerical discrepancy under default scaling (including update sequence and retained internal state); compare candidate status, constraints and selected plans on new trajectories. A production design needs a supported API with reliable error reporting and additional warm-start checks. Only after that should closed-loop catch/retention and uninstrumented deadlines be evaluated.
