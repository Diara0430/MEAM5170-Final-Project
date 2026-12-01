# Extended hold outcome screening

## Design and limitations

The existing `hold_contact_dense_trace` runner was run with fixed timing,
seeds 1401 and 1402, cases 0, 1 and 4, and box and rock shapes. Each of the
12 shape/throw combinations has shadow, active and shadow-repeat branches.
No machine learning or controller change was introduced. This small,
selected screening set is not a validated estimate of population success.
It uses simulator state and modeled contacts, not hardware measurements.

The project's `held` criterion requires an accepted plan, first hand contact,
no floor contact, continuous finger contact from 300 ms after contact, and
maximum object-palm displacement <= 25 mm for the 2 s hold window.
`qualified` also applies speed, acceleration, joint and actuator limits.
Failure flags below overlap and are not separate or mutually exclusive causes.

| Shape | Shadow held / 6 | Active held / 6 | Shadow qualified / 6 | Active qualified / 6 |
| --- | ---: | ---: | ---: | ---: |
| Box | 4 | 4 | 3 | 3 |
| Rock | 1 | 2 | 1 | 1 |

Among **contacted** box branches, shadow and active each had 2/6 with a
finger gap, 1/6 with floor contact, and 1/6 with over-25 mm displacement.
Among contacted rock branches, shadow had 3/5 with a finger gap and active
2/5; each had 0/5 with recorded floor contact and 1/5 with over-25 mm drift.
Rock 1402/1 made no hand contact in either branch: its post-contact failure
flags are unknown, not zero. These counts can overlap within a branch.

The changed hold outcome is rock 1402/4: shadow has a 150 ms longest raw
finger gap and held=0; active has no detected gap and held=1. Active still has
qualified=0 because the run's peak joint acceleration is approximately
11.66 rad/s², above the 4 rad/s² project bound. In box 1401/1 and 1401/4 no
active adjustment was applied, so their paired rows are not evidence about
the intervention. First-contact timestamps match in all 11 pairs where both
contacted. The 11 available shadow/repeat frame files are byte-identical;
this does not verify first-contact full state or all hidden controller/solver
state. In the remaining pair neither branch contacted the hand.

`branches.csv` gives per-policy events; `pairs.csv` gives paired outcomes and
repetition checks. The archived `seed1401` and `seed1402` folders contain
trial rows and dense frame/motion CSVs; raw contact-point CSVs are omitted to
limit size. Event times are relative to first contact. An empty field denotes
not observed or unavailable, not a zero time. Peak and force values are
simulated, and the drift is a running maximum rather than surface slip.

## Reproduce

From the repository root, set `$env:OPENBLAS_NUM_THREADS='1'`, then:

```powershell
& 'D:\test code\.venv\Scripts\python.exe' -m experiments.hold_contact_dense_trace --seed 1401 --shapes box rock --cases 0 1 4 --output-dir runs/hold_extended_1401
& 'D:\test code\.venv\Scripts\python.exe' -m experiments.hold_contact_dense_trace --seed 1402 --shapes box rock --cases 0 1 4 --output-dir runs/hold_extended_1402
& 'D:\test code\.venv\Scripts\python.exe' -m experiments.summarize_extended_hold --inputs runs/hold_extended_1401 runs/hold_extended_1402 --output-dir runs/hold_extended_summary
```
