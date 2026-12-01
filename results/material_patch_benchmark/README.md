# Material-contact tracker: kinematic benchmark

This benchmark drives a 25 mm radius sphere along a plane at 20 mm/s for
0.4 s, with a 2 ms sample interval. MuJoCo computes contacts, normal forces
and contact Jacobians at each prescribed state. The same production observer
and 2 mm consecutive-point association are used; the hand is replaced by a
fixed plane. This is a prescribed kinematic test, not a dynamic catch.

| Case | Loaded samples | Distinct tracks | Final anchor separation | Median tangential speed |
| --- | ---: | ---: | ---: | ---: |
| Rolling, omega = v/r | 201 | 1 | 0.152 mm | 0.040 mm/s |
| Sliding, omega = 0 | 201 | 1 | 8.000 mm | 20.000 mm/s |
| Rolling, 20 ms contact gap | 191 | 2 | 0.031 mm after reset | 0.040 mm/s |

The first sample after the gap starts a new track, with age 1 and zero anchor
separation. Assertions check these results whenever the script is run. The
small nonzero rolling velocity reflects the soft-contact geometry, and the
nonzero finite-time rolling anchor separation follows from tracking the two
original material points on a curved body. Therefore anchor separation is
not cumulative slip and cannot by itself distinguish rolling and sliding.
The tangential-velocity and material-anchor measurements should be read
together, not treated as an independently validated slip classifier.

The test does not validate multiple simultaneous contacts, curved/irregular
object geometries, sudden contact-point reassociation, noisy measurements, or
force estimates in a real grasp. Sample rows are in `samples.csv`.

Run from the repository root:

```powershell
& 'D:\test code\.venv\Scripts\python.exe' -m experiments.material_patch_benchmark --output-dir results/material_patch_benchmark
```
