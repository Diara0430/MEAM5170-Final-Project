# Hold-phase compliance: paired simulation study

This is a model-based experiment in simulation. It does **not** measure or control real contact
forces in the realizable mode, and it does not use machine learning. The candidate reduces the
effective position-servo gains using joint state after a 20 ms-delayed binary touch signal, with
a minimum 80 ms smooth transition. The candidate was fixed before aggregate development review;
see [the protocol](PROTOCOL.md) for the assumptions, timing and literature.

## Development: predeclared 0.75 gain, 300 ms after detected contact

Eight DEV scanned objects, seeds 1301–1306, 8 throws each: held **268/384 → 269/384**,
qualified **98/384 → 98/384**, floor-after-contact **60/384 → 58/384**. Paired held discordance
was 1 lost / 2 gained (exact McNemar p = 1.0); qualified was 1 lost / 1 gained (p = 1.0).
Four original shapes: held **177/192 → 175/192**, qualified **81/192 → 80/192**. The four
predeclared gain/delay variants and their per-finger diagnostics are in
[development/summary.csv](development/summary.csv) and [development/paired.csv](development/paired.csv).
All original/adapted variants had the same planner admission, contact occurrence and first-contact
time within each paired throw. The compared pre-contact full states were not recorded here.

## Independent confirmation: new seeds 753001–753006

| Condition | Baseline held / qualified | Candidate held / qualified | Held lost / gained | Held McNemar p |
|---|---:|---:|---:|---:|
| Eight TEST scanned objects | 286 / 119 of 384 | 288 / 120 of 384 | 2 / 4 | 0.6875 |
| Four original shapes | 159 / 76 of 192 | 158 / 76 of 192 | 3 / 2 | 1.0 |
| Ball, calm | 44 / 37 of 48 | 45 / 38 of 48 | 0 / 1 | 1.0 |
| Ball, steady wind | 20 / 14 of 48 | 20 / 14 of 48 | 0 / 0 | 1.0 |
| Ball, gust | 18 / 6 of 48 | 18 / 6 of 48 | 0 / 0 | 1.0 |

The untouched scanned-object hold and qualification counts rose by only two and one throws,
respectively; the original-shape hold count fell by one. There is no convincing evidence of a
reproducible improvement, so **the candidate is not adopted as the default**. Exact tests and
the full per-throw records are in [confirmation/paired.csv](confirmation/paired.csv),
[ball_confirmation/ball_paired.csv](ball_confirmation/ball_paired.csv), and
`runs/hold_compliance/confirmation/`.

For TEST scanned objects the median of each throw's median hold load was 122.87 N baseline and
123.51 N candidate; the comparable palm-relative center-speed medians were 3.96 and 4.08 mm/s.
These quantities are simulation outputs conditioned on available hold samples. Center-relative
speed is not local contact-point slip, and individual contact ratios use the largest loaded-point
ratio per group, summarized only where a contact point has at least 0.1 N. The large loads are
not calibrated hardware measurements and the absence of a load reduction is a negative result.

## Controls and verification

Two default-off results exactly matched all 31 fields of previously archived rows after projection
onto the old schema: [default_off_archive_checks.csv](default_off_archive_checks.csv). A separate
smoke test recorded the first signal at true contact +20 ms; no actual contact time is provided to
the controller. Per-solve process and wall timing samples are in [per_solve_timing.csv](per_solve_timing.csv)
and [ball_per_solve_timing.csv](ball_per_solve_timing.csv); Windows process CPU readings are quantized
in about 15.625 ms steps, and parallel background work affected wall time. They are diagnostics,
not proof that a physical control deadline can be met.

## Exploratory reference controls (development only)

| Object group | Comparison | Baseline held / qualified | Reference held / qualified |
|---|---|---:|---:|
| Eight DEV scanned objects | Known-model torque cap, realizable | 268 / 98 of 384 | 147 / 49 of 384 |
| Four original shapes | Known-model torque cap, realizable | 177 / 81 of 192 | 62 / 31 of 192 |
| Eight DEV scanned objects | Tactile force reference, upper bound | 274 / 217 of 384 | 274 / 217 of 384 |
| Four original shapes | Tactile force reference, upper bound | 176 / 130 of 192 | 175 / 129 of 192 |

[Detailed diagnostics](references_fixed/) and the paired tables record loads, drop outcomes,
friction ratios and exact tests. The cap reduced simulated loads but also substantially reduced
retention; its assumptions and Jacobian mapping do not guarantee enough physical grip. The tactile
reference uses exact simulator contact forces and zero-delay true-state feedback, so it is not a
realizable result. It did not improve the aggregate outcomes. Neither reference is adopted.
These exploratory options were added after inspecting gain-sweep data and were not independently
confirmed; their comparisons are not the previously registered confirmation experiment.

The initial tactile run had an actuator-limit bug that zeroed unrestricted actuator commands.
Its tactile outcomes are invalid. The original files remain in `runs/hold_compliance/references/`
for audit, and the same tactile cases were rerun after a tested correction in
`runs/hold_compliance/tactile_fixed/`; only corrected results are presented here. See
[PROTOCOL.md](PROTOCOL.md) for the correction and information assumptions. All qualification
limits, default controller settings and the original contact model remain unchanged.
