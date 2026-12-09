# Presentation timing and optional setup optimization

The presentation runner now accepts `--timing measured|fixed` for the fixed-ball, mobile and
shape demonstrations. The default is measured unless `MEAM_TIMING` is explicitly set; fixed mode
freezes the decision clock and retains the modeled 20 ms plan handoff. It is an idealized
comparison, **not proof of real-time feasibility**. The dual-cart demo is outside this timing
validation and does not accept these flags.

Only the default one-shot fixed-ball and default box fixtures were tested for repeatability here.
Other policies and object modes may use additional deadline-aware components and must be audited
individually before assuming their complete behavior is deterministic.

`--fast-demo` is optional and defaults off. It caches OSQP's algebra backend selection while still
creating a fresh QP solver for each candidate, and reuses a MuJoCo probe after `mj_resetData` rather
than allocating one per candidate. It does not use the experimental private OSQP update interface;
the latter has no established numerical-equivalence guarantee. `--profile-times` records per-call
MPC, arm-filter and hand elapsed and process CPU times, and is allowed only under fixed decision
timing because instrumentation changes measured deadlines. Per-call data and logs are under
`runs/demo_timing_optimization/`.

## Repeated complete demonstrations

Five serial single-shot repeats each were run for fixed ball seed 16821 and box seed 21041/case 0;
these are reused example fixtures, not fresh distributional performance estimates. The prior
December 5 audit used a different environment and found 0/5 ball holds; it is not a paired
before/after comparison to the table below. Python 3.14.7, MuJoCo 3.14.0, NumPy 2.5.3, SciPy 1.18.1,
OSQP 1.1.3, OPENBLAS/OMP threads 1. Runs were serial; true machine idleness was not independently
verified.

The pre-change fixed baseline used `MEAM_TIMING=fixed` because the old audit script had no
`--timing` flag. Its saved metadata contains the old generic wording about measured deadlines;
that wording does not describe this baseline. Actual fixed-mode decisions and repeatability were
checked in the output. The measured baseline and both post-change datasets use explicit flags.

| Timing | Configuration | Ball held / qualified | Box held / qualified | Box QP overruns / calls | Box plans applied |
|---|---|---:|---:|---:|---|
| measured | original | 5/5 / 5/5 | 5/5 / 5/5 | 9/215 | 34, 35, 35, 36, 36 |
| measured | `--fast-demo` | 5/5 / 5/5 | 5/5 / 5/5 | 0/215 | 37 in each |
| fixed | original | 5/5 / 5/5 | 5/5 / 5/5 | 0/215 | 37 in each |
| fixed | `--fast-demo` | 5/5 / 5/5 | 5/5 / 5/5 | 0/215 | 37 in each |

The fixed-clock physical and decision fields were exactly equal across the ten baseline/optimized
runs for both fixtures. Three timing-only box fields (`camera_max_ms`, `near_p95_ms`,
`last_near_step_ms`) were excluded because they are intentionally measured in real time, so the
full JSON documents are not byte-identical. This comparison is not a proof of numerical equivalence
for all poses or solver versions. Results do not establish safe hardware operation.

## Profiling

The unoptimized box's cProfile run reported average cumulative times of 24.84 ms/MPC solve,
0.424 ms/arm-filter command and 0.723 ms/hand command. With `--fast-demo`, the corresponding
instrumented averages were 8.84, 0.361 and 0.478 ms. The ball's corresponding before/after
values were 6.78/2.96, 0.286/0.249 and 0.386/0.218 ms. These are cProfile-instrumented wall
measurements for single runs, with overlapping cumulative times and profiler overhead. Function
names and raw `.prof` files are saved with the runs. For an additional non-cProfile per-call
instrumentation, see [profile_summary.csv](profile_summary.csv); Windows `process_time_ns` in
this environment changes in approximately 15.625 ms increments, so sub-step CPU medians are
quantized and must not be interpreted as zero computation.

`repeats.csv` is the complete 20-run table. Measured QP overrun rates vary with scheduling, Python,
OSQP and machine load. The real on-device command and processing latency remain unvalidated.

## Reproduce

From the repository root:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python presentation/code/run.py fixed --shots 1 --seed 16821 --timing fixed --fast-demo --output runs/demo_ball.json
python presentation/code/run.py shape --object box --cases 0 --seed 21041 --timing fixed --fast-demo --output runs/demo_box.json
python presentation/code/repeat_audit.py --timing measured --fast-demo --repeats 5 --output-dir runs/demo_repeat_new
python presentation/code/run_integration_tests.py
```

For recording deterministic demonstration videos, use `--timing fixed --fast-demo` and state that
the decision clock is idealized. The runner emits JSON, not a video recorder; the existing rendering
pipeline must be used for an actual clip.
