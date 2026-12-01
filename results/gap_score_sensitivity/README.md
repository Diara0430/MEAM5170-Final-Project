# Contact-gap scoring sensitivity and the hold-window boundary

## Key correction

The previous `hold_mechanics` report said the active 2101/case 0 cuboid branch had one 2 ms sample without finger contact **inside the hold scoring window**. That is true but incomplete. The original full digit trace shows that finger contact was already absent from post-step 256 ms through 300 ms, returning at 302 ms. The observed uninterrupted absence was therefore **46 ms**, of which only the final 2 ms falls in the scoring window beginning at 300 ms. This boundary effect makes a 2 ms allowance measured only inside the scoring window misleading.

During this same event, the object center moved 23.226 mm relative to the palm between the first absent sample at 256 ms and 320 ms (20 ms after the last absent sample). In contrast, the change between 300 and 320 ms was 1.918 mm, and the run's maximum drift from the scoring reference at 300 ms was 2.461 mm. These are different reference points and time spans, so the numbers are not contradictory. The full displacement is not proof of slip: the object may be moving, rotating or briefly supported by the palm; contact with the palm was present at the 300 ms scoring sample. The branch never touched the floor and did not exceed the project's 25 mm post-300 ms drift threshold, but failed its strict finger-contact condition. No scoring or controller rule has been changed.

![Contact gap across hold boundary](boundary_gap.png)

## Offline analysis

The input comprises all 32 policy branches archived in `results/hold_mechanics`: four distinct release configurations, two shapes and four policy branches each. These branches and shapes are not independent replicates; the sphere results retain the inherited synthetic orientation assumption documented there. All digit traces cover the scoring window in these runs. The script reconstructed the archived strict `held` outcome correctly in all 32 branches before reporting counterfactual scores. This check is limited to these accepted, completed trajectories and does not change or execute the simulation.

Within each trajectory, contiguous missing **raw finger contact** samples in the 300–2300 ms scoring interval are found at 2 ms resolution. A scoring-window-only counterfactual allows each individual gap up to 0, 2, 6, 10, 20 or 50 ms while keeping floor and 25 mm drift rules unchanged. A second sensitivity column extends any missing interval backwards before 300 ms to its first observed absent sample. This extended measure includes the pre-window portion but does not count gaps entirely before the scoring window; if the beginning is unobserved, the interval is marked censored and a pass cannot be inferred. Duration uses number of consecutive absent steps times 2 ms. This is an exploratory offline sensitivity analysis, not a recommendation to permit any particular gap.

For original vs experimental phase-delay on box cases only:

| Rule | Original | Experimental |
| --- | ---: | ---: |
| Strict existing score | 2/4 | 1/4 |
| Allow up to 2 ms inside scoring window | 3/4 | 3/4 |
| Allow up to 2 ms including observed pre-window part | 3/4 | 2/4 |
| Allow up to 20 ms including observed pre-window part | 3/4 | 3/4 |
| Allow up to 50 ms including observed pre-window part | 4/4 | 4/4 |

These counts are descriptive of four selected boxes, not estimates of success or validation of a safe threshold. In 2102/case 1 the original's 2 ms gap was followed by 4.732 mm palm-relative center displacement by 20 ms after the last absent sample, despite being eligible to pass a 2 ms tolerance. In 2102/case 4, the original's 24 ms absence was followed by 7.579 mm displacement between the start and 20 ms after the last absent sample; the whole interval is 42 ms, not 20 ms. These observations show why duration alone is insufficient to assert a stable catch. They are not conclusions about contact-surface slip or impending drops. They also show that thresholds can change labels without changing the physical trajectory.

`trials.csv` includes strict, window-clipped and full-observed-gap scores, floor and drift, with missing/censored states. `episodes.csv` retains each branch's scoring interval, full observed onset/duration, recovery sample, palm-load diagnostics and change in palm-relative position up to 20 ms after the last absent sample. Original, shadow and repeat episodes are intentionally retained but correlated. The 2 ms offset between physics step-start force data and digit/motion post-step data is not relevant to these post-step digit and motion comparisons. The observed raw-contact flag and simulated force are ideal model data; they are not validated tactile hardware measurements.

[Multimodal robotic failure handling](https://pmc.ncbi.nlm.nih.gov/articles/PMC7982538/) motivates examining contact loss alongside other signals, but its gripper and physical setup differ and it does not justify the numerical thresholds tested here. Next, analyze motion from **before** loss through recovery, including support from palm and other fingers, angular motion, sensor latency and actuator reach; test those metrics on new throws and physically different objects before considering any scoring or controller adjustment. No machine learning is used.

## Reproduce

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MPLBACKEND='Agg'
python -B -m experiments.contact_gap_scoring --inputs results/hold_mechanics/box results/hold_mechanics/ball results/hold_mechanics/box_2102 results/hold_mechanics/ball_2102 --output-dir runs/gap_scoring
python -B -m experiments.plot_gap_scoring --case-dir results/hold_mechanics/box/case_0 --output runs/gap_scoring/boundary_gap.png
python -B -m unittest experiments.test_contact_gap_scoring
```
