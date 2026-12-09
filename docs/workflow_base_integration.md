# Workflow: connect the mobile base to the wind-aware, predictive-contact catcher

Hand this file to the coding agent. Work in the repository root
`MEAM5170-Final-Project`. Read every file named in "Context" before editing.

## Goal

The mobile-base runtime (`presentation/code/runtime/`, single cart and two carts) and the fixed-arm
final controller (`experiments/final_catch.py`) were developed separately. Make the single-cart
ball catcher use the fixed-arm pieces that matter for wind and joint limits, and show with paired
trials whether it helps:

1. the wind-gated flight estimate (`controllers/wind_track.py`, `WindTrack` + `WindAwarePlanner`);
2. the best-effort MPC fallback (`controllers/wind_track.py`, `best_effort`, 0.08 m);
3. predictive contact for the arm filter (`experiments/mpc_ball_catch.py`,
   `run_case(post_contact_object="predictive", contact_detection_delay=0.020)`);
4. the base request (`controllers/base_interface.py`, `base_request`): base moves only by the part of
   the predicted intercept offset beyond 0.15 m and must arrive before `crossing_time`.

## Hard constraints

- No learning of any kind (no fitted policies, no regression on outcomes, no neural networks).
  Only estimation, MPC/QP and model-based control.
- Do not change existing defaults or archived results. New behaviour is opt-in by flag.
- Use fixed decision timing (`controllers/timing.py`, `--timing fixed` / `MEAM_TIMING=fixed`) for
  every comparison, so paired runs are bit-for-bit reproducible. Report real CPU time separately.
- Paired comparisons: same seeds, same throws, same wind; exact McNemar test on per-throw outcomes.
- Tune only on development seeds; confirm once on fresh seeds chosen before running.
- Keep `OPENBLAS_NUM_THREADS=1`. Run one process per seed group in parallel.
- Do not commit; leave a summary of changed files and results.

## Context to read first

- `HANDOFF.md` (interface, frames, timing caveats, reference numbers)
- `experiments/final_catch.py`, `controllers/base_interface.py`
- `experiments/wind_rolling.py`, `controllers/wind_track.py`, `results/wind_rolling/README.md`
- `experiments/mpc_ball_catch.py` (`run_case`: `contact_detection_delay`, `post_contact_object`)
- `results/perception_audit/README.md` (why predictive contact is needed)
- `presentation/code/runtime/meam517_catching.py` (subcommand `mobile`) and the scenes in
  `presentation/code/runtime/scene_setup/` (`mobile_scene.py`, `two_cart_scene.py`)
- `presentation/evidence/README.md` (single-cart protocol, scoring, cohorts)

## Steps

1. **Map the mobile pipeline.** In `presentation/code/runtime`, find where the single-cart run creates
   the observer, the planner (MPC), the arm tracker/filter, the hand controller and the base command.
   Write a short note (`docs/base_integration_notes.md`) listing, for each, the class and file, and
   how the base pose enters the arm planner (is the ball estimate expressed in world or cart frame?).
2. **Frame correction.** All fixed-arm controllers assume the arm base is the world origin. In the
   mobile runtime, express every delivered camera sample and every predicted point in the current arm
   base frame (subtract the cart pose at that time, rotate if the cart can yaw), or confirm the
   runtime already does. Add a unit test: a ballistic ball and a moving cart give the same predicted
   intercept in the arm frame as a static cart with the shifted ball.
3. **Opt-in wind estimate and fallback.** Add a flag (for example `--wind-estimate`) to the mobile
   runner that swaps the flight observer for `WindTrack` (with the cart-frame correction from step 2)
   and wraps the planner with `WindAwarePlanner` and `best_effort(..., 0.08)`. If the mobile MPC is
   not a `CatchingMPC` subclass, port the same two ideas: predict with `estimate.gravity`
   (g + a_w) and, when no candidate meets the terminal bound, re-solve with the terminal error as a
   bounded cost.
4. **Opt-in predictive contact.** Add a flag (for example `--predictive-contact`) that runs the
   mobile catch with `contact_detection_delay=0.020` and `post_contact_object="predictive"` (or the
   equivalent in the mobile run loop), and a hand controller that reads no contact forces
   (`controllers/blind_hand.blind`). The cart must not move during the predicted-contact window
   unless its motion is included in the arm filter's one-step model; simplest is to require the cart
   to finish its motion before the predicted contact.
5. **Base request.** Log `base_request` every camera frame (as `final_catch.BaseLog` does) and, under
   a flag, use it as the cart target: move only by `displacement`, finish before
   `crossing_time - 0.15 s`. Compare with the runtime's existing cart policy.
6. **Wind for the mobile scene.** Apply `experiments/wind_profiles.WindForce` with `wind_for(profile,
   seed, case, duration)` so the mobile runs see calm / steady / gust / strong wind.
7. **Experiments (fixed timing).**
   - Development seeds: pick 6 unused seeds; 3 wind profiles (+ `strong`); policies:
     existing mobile policy; + wind estimate + fallback; + predictive contact; + base request; all.
   - Fresh confirmation: 12 new seeds, only the best combination vs the existing policy.
   - Record per throw: launched, touched, held, qualified, peak joint speed/acceleration, cart travel,
     base request at first estimate, predicted vs actual crossing time, CPU time per MPC solve.
8. **Tests.** Add unit tests for the frame correction, the base-request use and each new flag's
   default-off behaviour (defaults reproduce existing runs exactly on two fixtures).
   Run `python -m unittest` over all `experiments/test_*.py` and `presentation/evidence/verify.py`.
9. **Write-up.** `results/mobile_integration/README.md`: setup, tables (held / qualified per wind
   profile, paired p values), what changed, what did not help, limits. Keep raw runs in `runs/`.

## Acceptance

- With all new flags off, the mobile runner reproduces two archived fixtures exactly.
- Every new flag has a unit test; all repository tests and `verify.py` pass.
- The README states seeds, timing mode, sample sizes and paired tests, and separates development from
  confirmation results.
- Strong wind: report how often the arm-only catcher fails and how often the base request makes the
  intercept reachable (this is the main reason to integrate).
