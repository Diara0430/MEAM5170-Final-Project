# Collision-geometry gaps after loss of hand support

## Method

This observer-only study measures each digit group's and palm's closest **collidable MuJoCo geometry** to the cuboid, including times with no detected hand-object load. It extends `results/contact_gap`, which measured distance from a fingertip body origin rather than collision surfaces. The smallest signed `mj_geomDistance` over the group's compatible collision geoms is queried every 10 ms through 800 ms after first contact, or until the run ends. Positive values denote separated collision geometries; negative values are signed penetration estimates. The nearest geom can be any link in a group, not necessarily a fingertip. Each query uses a separate `mjData` copy and the native collision pipeline, and is never passed to a controller.

The 100 mm distance cutoff is a right-censoring bound, not a measured 100 mm gap. A second 50 mm cutoff is recorded as a consistency check. Values that are below both cutoffs agreed to displayed precision in this dataset; this comparison does not validate their physical accuracy. Where the nearest geom also had a solver contact, its recorded minimum `contact.dist` is saved for comparison. Contact manifold selection and numerical details can cause differences; hand collision meshes are convex collision representations, and the sometimes-large negative values are **not** a measurement of real material deformation. The test verifies a known sphere-to-sphere distance and the cutoff behavior. [MuJoCo's documentation](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html) describes signed-distance and cutoff semantics.

A sampled gap row's timestamp is the **start** of the 2 ms contact step; its load comes from that completed step, and digit/floor traces use the post-step time. The loaded mask uses the existing 0.02 N per-point threshold; no detected load does not necessarily mean geometric separation. `events.csv` reports the first 10 ms sample at or after 50 ms where no hand group was loaded, then the next sampled nonzero mask prior to ground contact if observed. Missing events mean none was observed in the sampled available window, not that load never disappeared between samples or later. A later loaded point is not evidence of a successful recapture.

## Paired runs

We used fresh throws: seed 2002 case 5 normal and seed 2003 cases 1, 4 and 7 noisy. Each has original, shadow, experimental phase-delay, and original-repeat branches from a matched recorded first-contact state; qpos, qvel, activation and controls matched within 1e-9 for all 16 branches. Solver-internal and controller state are not guaranteed identical. The repeat branch uses the prior observer without geometry queries; original, shadow and repeat digit CSVs have identical file hashes in all four captures, though this does not establish that every internal quantity is identical or exclude timing effects in other scenarios. The collision-gap observer increases computational work.

| Seed/case | Original held | Shadow held | Experimental held | Original repeat held |
| --- | ---: | ---: | ---: | ---: |
| 2002/5 normal | 0 | 0 | 1 | 0 |
| 2003/1 noisy | 0 | 0 | 0 | 0 |
| 2003/4 noisy | 1 | 1 | 1 | 1 |
| 2003/7 noisy | 1 | 1 | 1 | 1 |

This is a small exploratory set, not an estimate of controller improvement. For 2002/5, all three measured branches still had sampled hand load through the 800 ms observation cutoff; original later failed the project's held scoring while experimental passed. The logged window cannot explain that later difference, and no mechanism is inferred from this pair.

For 2003/1 original, the first sampled all-groups-no-load instant was 150 ms (step start), with collision-geometry distances of approximately 0.55 mm for middle, 3.06 mm for ring and 3.91 mm for palm. The 160 ms sample had detected palm load again; at 180 ms no load was detected, at 210 ms palm load returned, and the 240 ms sample had middle load. Nevertheless the original branch failed the held criterion and reached the floor at 672 ms post-step. The active branch also failed the held criterion, although it retained detected load through the 800 ms cutoff and no floor contact was recorded by then. These sampled events show that absence of load can be temporary; they do not prove the hand could execute a safe corrective movement or that any particular recovery caused the outcome.

Raw samples include per-group distance, cutoff flags, nearest geom ID, solver-contact comparison, and load masks. `events.csv` includes all instrumented policy outcomes and sampling limits; ineligible captures remain in `captures.csv`. No machine learning is used and the default controller is unchanged. A next experiment should measure geometry and load **beyond 800 ms** for delayed failures, and evaluate whether a bounded, sensor-realistic intervention can act before separation under independent throws and varied object shapes.

## Reproduce

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MPLBACKEND='Agg'
python -B -m experiments.collision_gap_audit --seed 2002 --cases 5 --profile normal --output-dir runs/gap2002
python -B -m experiments.collision_gap_audit --seed 2003 --cases 1 4 7 --profile noisy --output-dir runs/gap2003
python -B -m experiments.analyze_collision_gap --inputs runs/gap2002 runs/gap2003 --output runs/gap_events.csv
python -B -m unittest experiments.test_collision_gap
```

Reruns may differ because planning and control use real deadlines. All positions and forces are simulator-derived; real-time vision/tactile latency, occlusion and force calibration are not modeled by this observer.
