# Demonstration replays

These six quarter-speed MuJoCo GIFs were rerun with fixed decision timing, the realizable sensing
configuration and `--object-policy predictive_tight25` for box/rock; the ball uses its existing
controller. They use selected historical illustrative throws (seeds 4001–4002), not the fresh final
evaluation cohort. The animation covers 350 ms before to 600 ms after first contact; held and
qualified labels come from the full simulation, not from this short clip alone. They are examples,
not estimates of success probability.

| Clip | Held | Qualified |
|---|---:|---:|
| ball_calm_success | 1 | 1 |
| ball_steady_success | 1 | 1 |
| ball_gust_success | 1 | 1 |
| ball_gust_failure | 0 | 0 |
| box_spinning_success | 1 | 1 |
| rock_success | 1 | 0 |

Each `_sheet.png` shows six frames for quick inspection. Reproduce from the repository root:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m experiments.render_final --output results/final_optimization_videos --object-policy predictive_tight25
```
