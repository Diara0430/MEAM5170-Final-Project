# Causal cuboid surface and fingertip forecasts

## Scope

This is an offline diagnostic, not a new grasp controller. It forecasts the free-flight cuboid surface using only position and orientation estimates delivered by the existing simulated observer, including its noise and latency. At each sampled time it selects the currently closest fingertip body origin, and forecasts 50 and 100 ms ahead. The simulated object's actual future state is kept separately and used only for scoring after the run. Forecasts with an endpoint at or after hand contact, on ground contact, or without an applied arm reference covering the horizon are excluded. No machine learning is used.

The moving-box forecast uses the existing ballistic center model and constant-angular-velocity orientation model. The first comparison holds the current estimated surface point fixed in world coordinates; the second projects the current fingertip onto the forecast box. The surface metric is the absolute signed distance of each predicted point to the actual future box surface. This does not measure correspondence to the same material point, account for collisions, or establish that the target is reachable. Large fixed-point errors mostly reflect object travel during the forecast horizon; they do not show that an existing controller keeps this point fixed.

For fingertip gap, the static baseline freezes the current fingertip. The motion forecast uses the currently applied arm reference at the horizon and freezes the finger joint angles. Both calculate their distance to the predicted box. These estimates are compared with the future simulated fingertip-body-origin to actual box distance (zero for a point inside the box). The actual future finger configuration can change. A body origin is not necessarily the actual contact point. There is no contact-aware dynamics, collision check, feasibility certificate, or guarantee that the arm reaches its reference.

The model assumes the known box geometry: aligned half-sizes 32, 21, 17 mm. The script rejects changed box geometry. Exact object pose is used only to generate simulated noisy observations and for offline scoring, not as an input to the forecast. This does not make the entire existing catch system hardware-ready or purely tactile. The recorder can change wall-clock planning behavior, so its catch outcomes are not an unbiased controller comparison.

## Held-out sample

Two seeds (1311 and 1312), four launch cases each, under normal and noisy observation profiles: eight physical throws and 16 simulated runs. One throw (seed 1312, case 2) produced no available applied plan in either observation profile and contributes no scored forecasts. The other seven throws per profile contribute multiple correlated snapshots; the snapshot counts are not independent trials.

| Profile | Horizon | Scored snapshots / throws | Fixed surface median / P90 (mm) | Moving surface median / P90 (mm) | Frozen-tip gap error median / P90 (mm) | Planned-arm gap error median / P90 (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal | 50 ms | 111 / 7 | 65.18 / 162.90 | 1.07 / 2.04 | 6.21 / 16.10 | 1.61 / 14.14 |
| Normal | 100 ms | 102 / 7 | 167.94 / 362.80 | 1.22 / 2.74 | 12.09 / 30.08 | 2.91 / 26.35 |
| Noisy | 50 ms | 129 / 7 | 67.36 / 153.92 | 2.13 / 5.11 | 6.63 / 16.46 | 2.49 / 13.79 |
| Noisy | 100 ms | 121 / 7 | 161.22 / 353.28 | 2.39 / 6.06 | 11.71 / 30.20 | 3.28 / 25.41 |

In this small sample, the median gap error was lower with planned arm motion in all seven scored throws in each profile/horizon. This is exploratory, not a statistical significance claim. Prediction errors remain substantial in the upper tail: for example, noisy 100 ms planned-gap error has a 25.41 mm P90. These results do not measure catch or retention improvement, and results should not be generalized to accelerated or irregular objects beyond this model.

![Forecast errors](summary.png)

`forecasts.csv` contains individual scored snapshots and the observation timestamps; `trials.csv` retains excluded-run counts, and `summary.csv` provides pooled snapshot statistics. Every saved position and orientation observation timestamp was checked to be no later than its prediction time. The diagnostic sample was generated before the final plotting/geometry guard was added; neither changes the forecast math.

## Reproduce

From the repository root, using the existing project environment:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python -m experiments.surface_forecast --seeds 1311 1312 --cases 4 --output-dir runs/surface_forecast
```

The script writes CSV files and an English plot. Planning is subject to execution deadlines, so exact outcomes and sample counts may vary across machines or runs. For a controller study, first extend the forecast into the contact phase using delivered observations and measured hand state, evaluate it on new launches with separate shadow and active conditions, and measure catch, retention, contact loads and joint limits. Include acceleration, observation failure and non-cuboid objects before claiming broader robustness.
