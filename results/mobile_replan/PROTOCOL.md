# Receding cart replanning: protocol (fixed before any development run)

**Candidate.** `--base-replan` (`presentation/code/runtime/experiments/mobile_replan_base.py`):
the native cart controller (`MixedBase`: native goal rule and height bands, settle lead 0.09 s).
At every fresh camera estimate, the cart re-plans from the current reference state to a stopped
goal ending at the **updated** `crossing - settle_lead`. Two limits apply:
- at most one replan per 40 ms;
- no change within 0.25 s of the predicted crossing.

If the full goal violates the native speed and acceleration limits (1.65 m/s, 6.2 m/s²), the goal
is moved toward the natural stopping point by bisection. If even that point is infeasible, the
current plan is kept. The catch is never cancelled. All constants were fixed a priori; none are
tuned on outcomes. No learning is used.

**Baseline.** The native cart with `--wind-estimate`. This is the policy selected and confirmed in
`results/mobile_integration`. The candidate adds only `--base-replan`.

**Common settings.**
- Fixed decision timing, three continuous shots per sequence, wind profiles calm, steady, gust
  and strong.
- The same seed gives the same launch tape, wind and noise for both policies.
- Unlaunched slots count as failures.

**Environment.** Python 3.14, mujoco 3.14.0, numpy 2.5.5, scipy 1.17.1, osqp 1.1.3. The team pins
osqp 1.0.0, which cannot be installed on Python 3.14. With 1.1.3 the default-off fixture 18891
differs from the archived one only at about 1e-9 (identical outcomes). For that reason **both
policies are run in this environment**, and nothing is paired against archived rows. Also checked:
with the flag off, the code change leaves the output of fixture 18891 byte-identical in this
environment.

**Cohorts.**
- Development: seeds 47001–47006.
- Confirmation: seeds 47101–47112. These seeds were frozen now; a search found them only in
  `docs/workflow_base_braking.md`, with no results.

**Decision rule.**
- Primary: qualified catches over all four profiles. Exact two-sided sign test on per-sequence
  differences in qualified counts (48 sequences in confirmation).
- Secondary, descriptive only: held, and per-profile per-slot McNemar.
- Adopt as an opt-in recommendation only if confirmation qualified improves with sign-test
  p < 0.05 **and** calm qualified drops by no more than 2/36.
- Development is a sanity check only. If development qualified is lower than baseline, stop and
  report a negative result without running confirmation. No parameters are changed after
  development.
