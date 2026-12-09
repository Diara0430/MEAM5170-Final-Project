# Long-task workflow: final optimization of the catching controllers

Hand this whole file to the coding agent. It is a multi-day task split into independent work
packages (WP). Do them in the order given; each WP ends with a short write-up and leaves the
repository passing all tests. Work in the repository root `MEAM5170-Final-Project`.

---

## 0. Ground rules (apply to every work package)

1. **No learning.** No neural networks, no fitted policies, no regression or optimization on trial
   outcomes, no learned stiffness profiles. Allowed: estimation (least squares, Kalman, hypothesis
   tests), MPC / QP / LQR, model-based and impedance control, analytic contact models.
2. **Defaults stay unchanged.** Every new behaviour is opt-in (constructor argument or CLI flag).
   With all new options off, two archived fixtures must reproduce bit-for-bit.
3. **Fixed decision timing for comparisons** (`controllers/timing.py`, `--timing fixed` or
   `MEAM_TIMING=fixed`). Report real CPU time per solve separately.
4. **Paired design.** Same seeds, throws, wind and camera noise for every policy. Per-throw outcomes,
   exact McNemar test (`experiments/wind_profiles.mcnemar_exact`). Report held and qualified.
5. **Development vs confirmation.** Tune only on development seeds/objects. Choose the final setting
   before running confirmation. Confirm once on fresh seeds (and, for objects, the held-out
   scanned objects `TEST` in `experiments/scanned_study.py`). Never retune after confirmation.
   Seeds already used anywhere in `results/` are not fresh; grep before choosing.
6. **Realizable setting first.** Headline numbers use the realizable configuration: predictive
   contact, contact signal 20 ms late, no per-contact force reading
   (`experiments/final_catch.py --setting realizable`). Use `upper_bound` only as a reference.
7. **Scoring is fixed.** Do not change the held / qualified criteria. If a criterion looks too
   strict, report a sensitivity analysis next to the official score, never instead of it.
8. **Environment.** `OPENBLAS_NUM_THREADS=1`; run one process per seed group in parallel; long runs in
   the background with logs under `runs/`. Do not commit; leave a list of changed files.
9. **Honesty.** Negative and null results are written up like positive ones. If a change helps on
   development but not on confirmation, it is not adopted.

Read first: `README.md`, `HANDOFF.md`, `results/final/README.md`,
`results/perception_audit/README.md`, `results/scanned/README.md`, `results/wind_rolling/README.md`,
`results/full_hold_drift_20261206/README.md`, `results/contact_solver_sensitivity_20261206/README.md`,
`results/contact_material_timestep_20261206/README.md`, `results/repeatability_20261205/README.md`.

---

## WP1. Demo and presentation robustness (highest priority, small)

**Problem.** `presentation/code/run.py` / `runtime/meam517_catching.py` use measured wall-clock
deadlines. The repeatability audit had 35–36 of 43 MPC solves over budget on the cuboid and 0/5 held
on the fixed-ball demo for one seed. Results depend on machine load.

**Do.**
1. Add `--timing {measured,fixed}` to the presentation runner (default unchanged) and pass it to
   `controllers.timing.set_mode`.
2. Profile one cuboid and one ball demo run: time per MPC solve, per arm-filter step, per hand step.
   Identify the top three costs (use `cProfile`).
3. Reduce cost without changing decisions: reuse OSQP solvers / warm starts where the code already
   allows (`controllers/qp.py`, `checked_reuse.py`), avoid re-creating `MjData` per call, skip
   diagnostics in demo mode. Verify identical outputs under fixed timing before/after.
4. Re-run the repeatability audit (`presentation/code/repeat_audit.py`) under measured timing on an
   idle machine and under fixed timing; report overruns and outcomes.

**Accept.** Same fixed-timing outputs as before; fewer overruns; README section with the
before/after table and a recommended command for recording demo videos.

---

## WP2. Hold-phase contact compliance (main controller improvement)

**Problem.** Failed holds show very high simulated finger normal loads (≈130 N vs ≈10 N in good
holds), persistent contact sliding (≈13 mm/s) and friction ratios ≈1 on middle/ring fingers
(`results/full_hold_drift_20261206`). The fingers are position servos that keep squeezing an object
embedded in the soft contact; squeezing harder moves the contact to the friction-cone boundary.
Lower finger stiffness (×0.75) gave +5.6 points on the cart (not significant).

**Idea (model-based).** After the object is caught, regulate grip effort instead of finger position:
hold a modest normal force that is enough to resist gravity and inertia with a friction margin.

**Do.**
1. Literature first: grasp force regulation with friction margin (e.g. internal-force / grip-force
   control, impedance with force saturation). Cite 2–3 sources in the README.
2. Implement an opt-in hand controller `HoldComplianceClosure` (subclass of the current default,
   `LeadClosure` / `SphereCageClosure`) that, from `t_hold` after contact (try 0.15, 0.30 s):
   - option A: lowers the finger position gains (kp scaled by 0.5–0.75, kv ∝ √kp) — no sensing;
   - option B: caps finger joint torque at a level computed from object mass, friction coefficient
     and a safety factor (e.g. required normal force N ≥ k·m·(g+a)/μ with k = 2) mapped through the
     finger Jacobian — no per-contact sensing, uses known object mass and μ (state it as an
     assumption);
   - option C (upper-bound reference only): uses simulated contact forces to keep each finger's
     friction ratio below 0.7. Label it as requiring tactile sensing.
   Ramp every change smoothly over ≥ 50 ms; never open the hand.
3. Development: the 8 DEV scanned objects + the 4 original shapes, seeds 1301–1306, realizable
   setting. Record the diagnostics already in `experiments/scanned_study.py` plus per-finger normal
   load and friction ratio during the hold.
4. Pick one option and parameter set on development only. Confirm on the 8 TEST scanned objects and
   fresh seeds for the original shapes and the ball (calm/steady/gust).

**Accept.** Paired tables (held, qualified, floor drops, hold normal load, slip speed); adoption only
if confirmation does not lose held catches significantly and improves held or qualified.

---

## WP3. Contact-model sensitivity, reported properly (analysis, no controller change)

**Problem.** Part of the sliding is numerical: MuJoCo NoSlip iterations reduce drift
(`results/contact_solver_sensitivity_20261206`), the soft contact (time constant 0.02 s) lets objects
sink 5–20 mm, and dt changes outcomes (`results/contact_material_timestep_20261206`). Current results
are all under one contact model.

**Do.**
1. Run the final realizable configuration on a fixed sample (e.g. 4 original shapes × seeds
   4001–4004, ball calm/steady) under: baseline; NoSlip 5; contact time constant 0.01 s with the
   0.5 ms step; friction ×0.75 / ×1.25. Same throws for all.
2. Report held/qualified per model setting as a sensitivity table; state which conclusions survive
   all settings (e.g. "predict contact beats waiting for touch") and which do not.
3. Use `experiments/drop_calibration.py` to give the hardware team the drop-test procedure that picks
   the contact parameters.

**Accept.** `results/contact_model_sensitivity/README.md` with the table and the list of robust
vs model-dependent conclusions. No defaults change.

---

## WP4. Close the predictive-contact gap (first-contact acceleration)

**Problem.** With predictive contact the qualified count is 151/384 on the original shapes vs 235 with
the true post-contact state; the remaining failures exceed 4 rad/s² at first contact because the
model object differs from the real one (pose and position errors).

**Do.**
1. Diagnose on development seeds: at predicted contact, log model-object vs true-object position
   and orientation error, and the timing error between predicted and actual contact. Correlate with
   peak acceleration.
2. Model-based options (opt-in), one at a time:
   - re-sync the model object to the latest camera estimate up to a short horizon before predicted
     contact (currently it stops re-syncing when the model object touches the hand);
   - robust one-step prediction: evaluate the arm torque against a few model-object poses within the
     estimated uncertainty and take the worst case (the repository already has
     `controllers/robust_contact_filter.py`; reuse its pattern);
   - a conservative braking reference inside the predicted contact window (lower acceleration cap
     for ±20 ms around predicted contact), as in reference spreading (van Steen et al., T-RO 2024).
3. Confirm the best one on fresh seeds with the realizable setting.

**Accept.** Paired table vs current realizable configuration; held must not drop significantly.

---

## WP5. Mobile-base integration

Follow `docs/workflow_base_integration.md` (separate file). Its headline question: how many strong-wind
and large-gust throws become catchable when the base follows `base_request`.

---

## WP6. Final evaluation, figures and report material

1. Re-run the final evaluation (`experiments/final_catch.py`, `experiments/final_summary.py`) with any
   adopted changes on one fresh seed set: ball calm/steady/gust/strong, original shapes, scanned TEST
   objects; realizable and upper-bound settings.
2. Regenerate figures with `experiments/make_figures.py` (extend it for new tables; keep the
   validated palette and style).
3. Re-render the demo clips with `experiments/render_final.py` using fixed timing.
4. Update `README.md`, `HANDOFF.md` and `results/final/README.md`: headline numbers, assumptions
   (simulation, ≈2 cm soft pad, known object model, motion-capture-grade pose, command latency),
   what was tried and not adopted, limitations.
5. Write `docs/report_outline.md`: problem, method (estimation, MPC, arm filter with predictive
   contact, hand timing, base), experiments and protocol, results, ablations, negative results,
   limitations, future work; each claim linked to the result file that supports it.

**Accept.** All tests and `presentation/evidence/verify.py` pass; every number in the README and
report outline traces to a CSV in `results/` or `presentation/evidence/`.

---

## Deliverable checklist (end of task)

- [ ] WP1 README section + runner flag + profiling notes
- [ ] WP2 controller (opt-in), tests, development and confirmation tables, adoption decision
- [ ] WP3 sensitivity README
- [ ] WP4 diagnosis + tested option(s) + decision
- [ ] WP5 per `docs/workflow_base_integration.md`
- [ ] WP6 final evaluation, figures, clips, README / HANDOFF updates, report outline
- [ ] `python -m unittest` over all `experiments/test_*.py` passes; `verify.py` passes
- [ ] List of changed files and a short summary per work package; nothing committed
