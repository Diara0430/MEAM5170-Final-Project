# Mobile cart deadline guard: negative result

The default-off `--base-deadline-guard` candidate detects when the current base curve would finish
after a newly estimated crossing minus 150 ms. It cancels the active catch, requests arm braking,
and constructs a smooth cart stop from measured cart position and velocity. If no candidate
reference fits, it commands measured-position hold and records failure. The curve's speed,
acceleration and position are checked at 81 samples; this is not a proof of actual cart motion,
continuous-time feasibility or reaching the original requested displacement. There is no learning.
The experiment uses wind estimation, predictive contact, delayed contact and blind hand. The
[candidate and cohorts were fixed in advance](PROTOCOL.md); no retuning after confirmation.

## Independent confirmation

Twelve previously unused seeds, four wind profiles, three scheduled continuous slots each:
36 slots per wind and policy. Unlaunched slots count as failures. Each pair has the same launch
tape, wind and observation seeds, but earlier differences can change the robot's physical state
at subsequent throws. Counts are held / qualified out of 36.

| Wind | Baseline | Guard | Guard aborts | Baseline / guard low-speed samples* |
|---|---:|---:|---:|---:|
| Calm | 20 / 20 | 7 / 7 | 24 | 31/36 / 36/36 |
| Steady | 6 / 4 | 1 / 1 | 27 | 27/34 / 32/36 |
| Gust | 8 / 2 | 3 / 0 | 23 | 20/27 / 31/33 |
| Strong | 5 / 5 | 2 / 2 | 27 | 27/31 / 32/34 |

*Low speed means at most 0.02 m/s at the first available camera sample no more than 25 ms after
(actual free-flight home-height crossing minus 150 ms). Counts have different denominators where
slots were not launched or no sample was available. This is an empirical diagnostic, not proof of
stopping by the deadline: samples can occur after it, true free-flight crossings are evaluator-only,
and this does not establish reaching the requested goal. Predicted-deadline sample counts and
per-slot records are in [confirmation tables](confirmation_v2/).

The guard reduces catch success and is **not adopted**. On calm throws its held count falls by 13;
the per-slot two-sided McNemar p value is 0.00024, unadjusted. The per-slot test is descriptive,
not evidence of independent sequences, because slots share continuous history; there are also
multiple wind/outcome comparisons. Similar loss was visible in the
[development sample](development_v3/). The guard successfully created a sampled feasible stopping
reference for all its triggered confirmation cases, but the reference is not an actual-motion
certificate. Median distance from cart to the last pre-sample commanded target on guard runs was
about 100–179 mm across profiles, compared with 0.8–1.7 mm baseline. That target is not necessarily
the full original base request, and later policy trajectories are different. Early stopping does
not demonstrate the task is reachable.

## Evidence and limits

Per-throw records, samples, paired discordances and per-solve timings are under
[development_v3](development_v3/) and [confirmation_v2](confirmation_v2/), with source JSON in
`runs/mobile_deadline_guard/`. Recorded MPC process CPU medians are quantized at approximately
15.625 ms by this Windows clock; the guard invokes fewer solvers after aborting, and timings do
not establish worst-case real-time feasibility. The study was run with fixed decision timing and
parallel seed groups. The guard's optimization for a stop occurs inside the simulated control step;
its computational cost is not included in the MPC-only timing.

The initial development analysis accidentally compared some sample positions with a later goal;
it was corrected to use the latest commanded goal at or before each sample. The published
`development_v2` corrected that issue. A second audit found that the stored crossing time can be after contact, so `development_v3` and `confirmation_v2` restrict actual-crossing metrics to crossings before first contact. Counts and decisions are unchanged. The underlying rollouts, held and qualified counts,
and the frozen guard did not change.

All root experiment tests (226), presentation integration tests (18), two default-off fixed-timing
fixtures and the four archived evidence CSV checks passed. Next, develop a less conservative
causal feasibility-and-replan policy: attempt to preserve a reachable target, consider measured
velocity and tracking limits, and abstain only when a validated deadline or joint constraint cannot
be met. It must be evaluated with fresh sequence-level trials; the current guard remains a negative
reference and does not solve the mobile arrival requirement.
