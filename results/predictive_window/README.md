# Predictive-window acceleration margin

A single opt-in model-based candidate tightens the arm filter's one-step target from 3.8 to
2.5 rad/s² within ±20 ms of the delayed camera estimate reaching the current palm capture-point
height. The arm still uses the predictive contact model, the hand has a 20 ms contact signal
delay and does not read force, and the existing scoring rules remain unchanged. This target is
not a hard guarantee on actual acceleration. The candidate, parameters, cohorts and analysis were
fixed in [PROTOCOL.md](PROTOCOL.md); no learning or outcome-based parameter fitting was used.

| Cohort | Outcome | Baseline | Candidate | Baseline only / candidate only | Exact p (unadjusted) |
|---|---|---:|---:|---:|---:|
| DEV scanned (384) | held | 268 | 271 | 14 / 17 | 0.7201 |
| DEV scanned (384) | qualified | 98 | 126 | 18 / 46 | 0.00062 |
| Original development (192) | held | 177 | 175 | 4 / 2 | 0.6875 |
| Original development (192) | qualified | 81 | 96 | 8 / 23 | 0.01067 |
| TEST scanned (384) | held | 265 | 272 | 5 / 12 | 0.1435 |
| TEST scanned (384) | qualified | 100 | 128 | 12 / 40 | 0.00013 |
| Original confirmation (192) | held | 153 | 148 | 7 / 2 | 0.1797 |
| Original confirmation (192) | qualified | 69 | 80 | 6 / 17 | 0.03469 |

The held-out scanned improvement is 28/384 (7.3 percentage points) and qualifies the candidate
for further evaluation as an **opt-in object controller**. The original-shape confirmation held
count is 5 lower; the McNemar test did not detect a significant drop, but this is not proof of
non-inferiority. Statistical tests are per-throw and unadjusted; object/seed dependencies and
multiple outcomes limit their interpretation. The candidate is not validated for the ball, mobile
base, unknown geometry, unmodeled sensing errors or hardware. Defaults are deliberately unchanged.
Results are simulation outcomes under one soft-contact model; the separate
[contact-model sensitivity](../contact_model_sensitivity/README.md) shows strong model dependence.

The first-contact error diagnostic is documented [separately](../predictive_contact_diagnosis/README.md).
Paired tables are [development](development/paired.csv) and [confirmation](confirmation/paired.csv);
per-throw records are under `runs/predictive_window/`. Identical launch/noise seeds are paired,
but trajectories may diverge as soon as the tightening becomes active.

Under concurrent background workload a separate single-throw sample of 37 outer MPC solves per
policy measured mean process CPU 8.02 ms baseline and 9.29 ms candidate, wall 9.13 and 9.70 ms;
[raw samples](mpc_timing_sample.csv). Windows process clock is quantized roughly 15.625 ms, and
these samples are neither independent deadlines nor a real-time guarantee. The underlying legacy
`median_qp_cpu_ms` CSV field actually records wall-clock duration and is not CPU time.
