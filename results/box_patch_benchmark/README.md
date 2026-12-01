# Box contact correspondence benchmark

The production `MaterialAudit` observer is exercised with a 40 x 30 x 20 mm
box and a fixed plane. Poses are prescribed at 2 ms intervals; MuJoCo computes
contact geometry and normal loads. The test is kinematic, not an integrated
catch. A separate nearest-corner label in object-local coordinates checks
whether a continuing track stays near the same physical corner (within 1 mm).

| Scenario | Loaded contacts per step | Tracks created | Valid corner labels | Detected corner switches |
| --- | --- | ---: | ---: | ---: |
| Flat box, prescribed translation | 4 | 4 | 804 / 804 | 0 |
| Box rocking from -0.12 to +0.12 rad | 2 or 4 | 8 | 408 / 408 | 0 |

Tracks end when their contacts disappear. New tracks on reappearance are
expected; the test does not prove identity across contact gaps. Corner labels
cover this specific box/plane geometry only. The CSV contains one row per
loaded contact per sample, not statistically independent trials.

An additional deliberately ambiguous synthetic crossing places two points
within 2 mm of each other. The greedy matcher swaps the two supplied identities
(2/2). This demonstrates a possible mismatch when candidates are close; it is
not evidence that a swap occurred in either MuJoCo scenario or in a catch.
Solver contacts need not correspond to fixed physical features, so corner
labels do not generalize automatically to arbitrary curved contacts.

Do not interpret track IDs or anchor separation as independently verified
physical slip. Many-contact irregular shapes, noisy data, threshold sensitivity
and integrated catch outcomes remain to be tested. No controller was changed.

From the repository root:

```powershell
& 'D:\test code\.venv\Scripts\python.exe' -m experiments.box_patch_benchmark --output-dir results/box_patch_benchmark
```
