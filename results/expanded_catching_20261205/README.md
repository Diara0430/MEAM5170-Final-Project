# Expanded catching audit — 2026-12-05

Thirty serial trials in the presentation runner: five fixed-ball seeds 16821–16825 with one shot each; five cuboid seeds 21041–21045 with cases 0 and 1 (normal profile, pose policy). Every fixture was run twice, so trials are not independent draws. Fixture order was shuffled with a fixed seed; the same order was used in both repetitions. This small targeted set does not establish a general catch probability.

| Scenario | Trials | Touched | Held | Qualified | Fixture pairs with different held results |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ball | 10 | 10 | 6 | 6 | 0 / 5 |
| Cuboid | 20 | 20 | 14 | 13 | 2 / 10 |

All 30 processes completed successfully. In these runs the ball QP overrun counts were 0, while the cuboid counts ranged from 1 to 12 (median 3 out of 43 calls). All 20 cuboid trials applied at least one plan, including six not held. Four of six held ball trials had zero applied plans, and the recorded tactile fallback was applied in those four cases. Thus neither plan count nor overrun count alone determines success; contact, closure and retention require further examination.

One cuboid trial (seed 21045, case 1, repeat 2) held the object but was unqualified: peak joint acceleration was 11.346 rad/s² against the 4 rad/s² criterion. Its peak speed, force fraction and joint margin met their respective checks. The recorded peak is over the scoring interval; this file alone does not establish that impact caused the peak.

All six not-held cuboid trials recorded a close time and physical_hold=0. Five had reported drift above 25 mm; the remaining failure had 8.6 mm drift, demonstrating that drift alone does not explain every failure. Three failures had drift 26.5–28.2 mm and two had drift above 500 mm. These values are the recorded final diagnostics and do not identify when or why contact was lost.

For the continuous ball demo, `floor_before_next` is recorded after the scheduled release time; it must not automatically be interpreted as an accidental drop during the hold window. `held` uses the existing demo's scoring and is not proof of indefinite retention. The ball and box demos use distinct scenarios and scoring paths, so their rates should not be treated as a controlled shape comparison.

Metadata and package versions are in `metadata.json`; the code README recommends Python 3.12 but these runs used Python 3.14.7. Wall-clock deadlines make outcomes sensitive to computing conditions. A previous five-repeat audit found many more cuboid overruns under different conditions; this comparison alone cannot identify what caused the difference. The 30 raw JSON files, logs, trial CSV and per-fixture summary are retained here. `expanded_audit.py` in presentation/code reproduces this schedule by default; use a new output directory.
