# Whole-flight contact-model sensitivity

A fixed sample of four original objects and ball in calm/steady wind was run under the existing
realizable controller: seeds 4001–4004, cases 0–3, five contact settings, 480 total simulations.
Each task and setting has 16 throws. Every entry below is **held / qualified out of 16**; the
same throw, camera noise and wind seed are paired across settings. See [protocol](PROTOCOL.md),
[per-task summary](summary.csv), [paired lost/gained and exact McNemar tests](paired.csv), and
`runs/contact_model_sensitivity/` for per-throw records. These small, exploratory samples and
many comparisons do not establish population rates or significance after multiplicity adjustment.

| Task | Baseline | NoSlip 5 | 0.01 s + 0.5 ms | Friction ×0.75 | Friction ×1.25 |
|---|---:|---:|---:|---:|---:|
| box | 13/6 | 13/7 | 13/0 | 10/3 | 14/8 |
| cylinder | 13/6 | 14/4 | 13/0 | 11/5 | 13/8 |
| ellipsoid | 13/8 | 15/8 | 10/0 | 13/6 | 14/9 |
| rock | 11/3 | 11/3 | 8/0 | 12/1 | 12/2 |
| ball (calm) | 13/13 | 14/13 | 4/0 | 16/15 | 14/14 |
| ball (steady) | 11/6 | 15/12 | 3/0 | 9/4 | 9/5 |

## Interpretation and limitations

The existing controller physically held at least some objects in every tested task and setting;
the number held and qualified depended on the contact model. In this sample, **no trial was
qualified in the combined 0.01 s / 0.5 ms setting**, although some objects remained held. That
condition changes both softness and integration/control step; it cannot identify which caused the
change, nor prove convergence. The more severe peak accelerations are sensitive to a smaller
finite-difference interval. NoSlip and friction changes did not affect all tasks in the same
direction. Friction is changed on hand and projectile geometries; other collisions, including
projectile-floor interactions, may also change. No claim about predictive contact versus waiting
for touch can be made from this study because it contains no waiting-controller comparison.

Controller decision timing was fixed; it assumes computations meet deadlines. Actual outer MPC
solve timings are in [mpc_timing.csv](mpc_timing.csv), about 9 ms average process CPU per solve
for each setting in this run. Windows process timing is quantized around 15.625 ms, parallel
work affects wall time, and these averages do not prove worst-case real-time feasibility.

## Hardware calibration procedure

Use `python -m experiments.drop_calibration --output runs/drop_calibration.csv` to reproduce the
existing sweep. The supplemental [drop_calibration.csv](drop_calibration.csv) includes both
0.01 and 0.02 s time constants at 2 and 0.5 ms. For the actual pad and object, record object
mass, geometry, approach speed and incidence angle; film repeated drops at 240 fps or faster
and measure force with an instrument where available. Compare contact duration, penetration,
peak force and rebound across several speeds and repeats, then validate the selected model on
held-out speeds and separate friction tests. The 60 g simulated drop table is a starting point,
not a calibrated hardware measurement. `drop_calibration.py` uses a simplified fixed block and
normal flat impacts, so it does not by itself calibrate tangential friction or the whole hand.
