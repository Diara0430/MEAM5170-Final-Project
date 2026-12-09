# Seeded demo repeatability, 2026-12-05

This is a small same-seed repeatability audit, not an estimate of performance across the throw distribution. Five fixed-ball trials (seed 16821, one shot) and five cuboid trials (seed 21041, case 0, normal profile, pose policy) were run serially using the presentation runner. The CSV and ten JSON files contain the recorded results. See `metadata.json` for versions and thread settings. The demo README recommends Python 3.12; this audit used Python 3.14.7 and a different package stack, so it is not a reproduction of the archived poster protocol.

| Scenario | touched | held | qualified | zero applied plans |
| --- | ---: | ---: | ---: | ---: |
| Fixed ball | 5/5 | 0/5 | 0/5 | 5/5 |
| Cuboid | 5/5 | 2/5 | 2/5 | 3/5 |

All three unheld cuboid runs had zero plans applied and no recorded finger closure time. Both held cuboid runs applied at least one plan and closed at 1.026 s. In all five ball runs the ball touched, no plan was applied, no closing time was recorded, the ball reached the floor, and the tactile fallback reported `outside_capture_area`. This is an association, not proof that missed deadlines were the unique cause: feasibility, timing, contact geometry, gating and other factors have not been isolated.

The cuboid trials had 35–36 QP overruns out of 43 calls, including both successful and failed runs. An overrun count alone is not sufficient to explain success or failure. The result can change with measured solve and command timing, computer load, environment and dependencies. Per-tick returned plan, feasibility, deadline and application reasons need to be captured on this exact presentation path before changing control thresholds or making causal claims.

To repeat from `presentation/code`, run `python repeat_audit.py --output-dir <new-directory> --repeats 5`. The destination must not exist. The reusable runner additionally writes per-run stdout/stderr logs. These ten original runs were collected by a previous equivalent local harness, so their logs were not retained.
