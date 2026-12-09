# Full-horizon cuboid drift and support audit — 2026-12-06

This study reuses the root experiment's contact-state capture and detailed contact observer for seed 21042/case 0, normal observation, under measured timing. Three independent capture executions used the same deterministic throw fixture. Each captured trajectory was replayed through first contact with four branches: original, original repeat, shadow and active phase feedback. All 12 branches matched their own capture in recorded first-contact `qpos`, `qvel`, `act` and `ctrl` (maximum difference 0). The capture states themselves differ; neither all solver/internal controller state nor post-contact measured deadline decisions are frozen. Branches within a capture share that captured state and are not independent throws. Instrumentation samples every 2 ms and may affect real-time control decisions. No controller was changed or deployed.

| Original branch | Held | Qualified | Max drift (mm) | First >25 mm (s after contact) | Finger-contact gaps | Final rotation from 300 ms hold reference |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Capture 1 | 1 | 0 | 10.66 | — | 0 | 5.70° |
| Capture 2 | 0 | 0 | 28.60 | 1.886 | 0 | 10.31° |
| Capture 3 | 0 | 0 | 28.02 | 1.960 | 0 | 9.30° |

All four branches held in capture 1 and none held in captures 2 or 3; all were unqualified in these runs. Counts are not catch probabilities. Both failing original runs maintained raw finger contact throughout the hold window and had a 100% geometric stable-opposition proxy fraction; neither condition guarantees force closure or stable retention. The first capture's proxy fraction was 99.7%. First-contact conditions also differed: capture 1's first dominant hand part was palm and incoming normal relative speed was 4.42 m/s, whereas captures 2/3 had middle proximal contact as dominant and roughly 4.76 m/s. The impact state was not matched across captures, so one cannot assign the later drift to a single variable.

## Contact motion during hold

At each physics step, contact tangential relative speeds are computed with pre-step generalized velocities and contact-point Jacobians; force-weighted mean speed is calculated over loaded hand/object contact points, then its median is taken over the stated time window. A loaded point must exceed 0.02 N in the simulation. Values use time from first contact and align step-start motion to post-step frames by 2 ms. Contact points may change identity. Normal loads and friction ratios below are MuJoCo model outputs, not calibrated real-hardware measurements.

| Original branch | Median weighted tangential speed, 0.3–1.3 s | 1.3–2.3 s | Median middle / ring normal loads, 0.3–1.3 s |
| --- | ---: | ---: | ---: |
| Capture 1, held | 1.34 mm/s | 0.68 mm/s | 10.63 / 10.54 N |
| Capture 2, not held | 13.44 mm/s | 8.96 mm/s | 131.84 / 117.96 N |
| Capture 3, not held | 13.15 mm/s | 8.83 mm/s | 130.30 / 116.81 N |

The failing captures show persistent relative tangential motion and substantially higher simulated normal loads. Across the full 0.3–2.3 s window, median per-step maximum friction ratios for capture 2 were approximately 0.953 (middle) and 1.000 (ring); capture 1 values were 0.544 and 0.666. Ratios are each digit's maximum over its contacts with normal load >=0.1 N, and a value near 1 reflects the simulation's friction model. The evidence is consistent with contact-relative motion and drift even under high simulated loading; it does not prove real-world slip, a friction-coefficient shortage, or that increasing grip force would help.

`analysis/summary.csv` records 12 branches; `analysis/windows.csv` has per-digit normal-load and friction-ratio window summaries. The digit, tangential and joint CSVs preserve full 2.3 s traces. `analysis/drift_comparison.png` plots original branches of separate captures 1 and 2 with English labels; they are illustrative, not paired causal variants. The analyzer verifies timestamps and reproduces all 12 official strict held verdicts. Three focused analysis tests passed.

## Reproduction

From the repository root use `python -B -m experiments.full_hold_drift --seed 21042 --case 0 --captures 3 --timing measured --output-dir <new-directory>`, followed by `python -B -m experiments.analyze_full_hold_drift --input-dir <new-directory> --output-dir <new-directory>/analysis`. Use single-thread BLAS and run serially; measured outcomes can change. `plot_full_hold.py` here recreates the English figure for these archived captures. No machine learning is used.
