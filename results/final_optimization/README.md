# Final optimization evaluation

This fresh, fixed-timing evaluation contains 1,536 paired simulations: six seeds 960201–960206,
eight throws each, four original objects, eight held-out scanned objects and four ball wind
profiles, each in realizable and ideal-information upper-bound settings. The seed/cohort and
smoke-run disclosure are in [PROTOCOL.md](PROTOCOL.md). Object trials use the opt-in
`predictive_tight25` controller; ball trials use the existing ball controller. The public CLI
still defaults to `support`; see [candidate confirmation](../predictive_window/README.md).

| Task | Realizable held | Realizable qualified | Upper bound held | Upper bound qualified |
|---|---:|---:|---:|---:|
| Original shapes | 148/192 | 93/192 | 150/192 | 119/192 |
| Held-out scanned | 263/384 | 142/384 | 257/384 | 211/384 |
| Ball: calm | 44/48 | 38/48 | 44/48 | 39/48 |
| Ball: steady | 29/48 | 19/48 | 30/48 | 24/48 |
| Ball: gust | 19/48 | 4/48 | 22/48 | 11/48 |
| Ball: strong | 0/48 | 0/48 | 0/48 | 0/48 |

![Qualified catches](qualified_comparison.png)

The strong-wind fixed-base ball did not contact the hand in any of the 48 throws in either
information setting. This is not a mobile-base result. Realizable gust performance is also
limited. The upper-bound setting has additional ideal contact information and different hand and
arm feedback assumptions; it is not a hardware result or a clean ablation of one sensor.

[Summary](summary.csv) contains every task, held/contacted/qualified counts and descriptive
Wilson intervals; [paired.csv](paired.csv) contains per-throw information-setting comparisons.
[Raw records](../../runs/final_optimization/) contain every simulation key, outcome, relative
drift and per-trial summed process CPU/wall time. They do not separately record physical floor
contact, so an unheld result cannot be equated with a literal fall. Error bars and exact tests
assume independent throws; repeated object families and seed structure limit that assumption,
and no adjustment for multiple comparisons is applied. These results are conditional on the
registered throws, not a universal catch probability.

Decision time is fixed, so the experiment does not test hard real-time deadlines. The summary
reports process CPU and wall time averaged over outer MPC calls; under this parallel workload
Windows CPU readings were quantized approximately 15.625 ms. Average times do not bound worst
case. The scene assumes known object geometry, motion-capture-like orientation estimates and
soft whole-hand contact. See [contact sensitivity](../contact_model_sensitivity/README.md),
[mobile limitations](../mobile_integration/README.md) and [selected replay clips](../final_optimization_videos/README.md).
No learning is used.
