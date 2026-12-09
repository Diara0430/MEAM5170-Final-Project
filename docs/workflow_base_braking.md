# Long-task workflow: mobile-base timing, braking and abstention

Hand this whole file to the coding agent. Work in the repository root `MEAM5170-Final-Project`.
The base code belongs to a teammate (`presentation/code/runtime/`): every change is **opt-in**, the
native behaviour must reproduce exactly, and the write-up must make it easy for the teammate to
review and accept or reject each piece.

---

## 0. Ground rules

1. **No learning.** No neural networks, fitted policies, or tuning on trial outcomes. Allowed:
   estimation, trajectory generation, MPC/QP, analytic bounds, hypothesis tests.
2. **Research first.** Before each work package, spend a short, bounded search on published
   methods and open-source code for the same problem. Write 3–6 bullet notes with links in the
   WP's README. Suggested starting points:
   - Bäuml et al., kinematically optimal catching with a mobile humanoid (Justin, DLR): replanning
     of arm and base at every new prediction.
   - Online trajectory generation from an arbitrary moving state to a stopped target: Kröger's
     Reflexxes, and Ruckig (Berscheid & Kröger 2021).
   - Time-optimal braking under velocity and acceleration limits: bang-bang and trapezoidal
     profiles.

   Skip any learned method; "Catch the ball: inverse dynamics learning" is out of scope.
   **Installing any new package (e.g. `ruckig`) needs the user's permission.** Otherwise implement
   the analytic profile yourself; for 2-D translation with box limits that is small.
3. **Defaults unchanged.** Add new CLI flags to `meam517_catching.py`. With every new flag off,
   rerun the existing fixtures, `presentation/evidence/verify.py`, and one
   `runs/mobile_integration/deadline` sequence. All three must reproduce bit-for-bit.
4. **Fixed decision timing** (`--timing fixed`). Record CPU and wall time separately.
5. **Paired, sequence-level design.** Run the same seeds, slots, wind and noise for every policy.
   - Slots within one continuous sequence are dependent. The primary test is therefore per
     **sequence**: an exact sign test on per-sequence qualified counts.
   - Per-slot McNemar is descriptive only.
6. **Development vs confirmation.** Freeze the candidate and confirmation seeds before looking at
   development outcomes.
   - Proposed: development 47001–47006, confirmation 47101–47112.
   - Grep `results/`, `runs/` and `*.md` for these seeds first. If any is used, pick another
     unused block.
   - Never retune after confirmation.
7. **Scoring is fixed.** Use the existing held and qualified criteria. Report base telemetry next
   to them, never instead of them.
8. **No commits, no pushes.** At the end, list the changed files grouped by WP. Put every new
   script in `experiments/` or `presentation/code/runtime/experiments/`, not the repository root.
   Keep LF line endings: do not re-save `README.md` with CRLF.
9. **Honesty.**
   - Null and negative results are written up like positive ones.
   - Telemetry such as "stopped by the deadline" or "goal reached" is a diagnostic, not a
     catch result.
   - Evaluator ground truth is used only for scoring.

Read first:
- `results/mobile_integration/README.md`
- `results/mobile_braking_bound/README.md`
- `MOBILE_EXPERIMENT_PLAN.md`
- `HANDOFF.md`
- `presentation/code/runtime/experiments/mobile_observed_catch.py` (`ObservedBase`)
- `presentation/code/runtime/experiments/mobile_base_integration.py` (`RequestBase`, `LockedBase`)
- `presentation/code/runtime/experiments/two_cart_arrival_margin.py` (`cart_travel_time`)

---

## 1. What exists and what is missing

`ObservedBase` already brakes. It plans a quintic from the cart's current state to a **stopped**
goal (end velocity and acceleration zero), ending `settle_lead` before the predicted crossing:
0.10 s natively, 0.15 s in `RequestBase`. Speed and acceleration are limited to 1.65 m/s and
6.2 m/s²; if the full move is infeasible, the goal is shortened.

Gaps found in the code and the deadline audit:

| # | Gap | Where |
| --- | --- | --- |
| G1 | At most **one** revision after the first plan (`adjusted` flag). | `ObservedBase.command` |
| G2 | A revision keeps the **old end time** (`end = self.curve.x[-1]`). If the new forecast moves the crossing earlier, the stop stays late. | `ObservedBase.update` |
| G3 | `RequestBase.update` returns early when the current plan's stop is already later than the revised deadline. The cart **keeps the late plan** instead of replanning or braking. In the audit, 25/36 strong-wind slots had such a late stop. | `RequestBase.update` |
| G4 | A plan that violates the limits is silently dropped (the old curve is kept). No plans are made within 0.36 s of the crossing. There is no explicit brake or abstain path. | `ObservedBase.update` |
| G5 | The 15 cm arm radius is empirical. The base moves only the excess beyond 15 cm, so it often stops with the target at the edge of the arm's workspace, where catches are weakest. | `RequestBase.goal_for_contact` |
| G6 | The first plan waits for the first estimate plus 20 ms. Early estimates are noisy, so the first goal can be far off, and later revisions are blocked by G1–G3. | `ObservedBase.command` |

Base telemetry from the strong-wind confirmation:
- 0/35 locked and 3/32 request crossings were inside the 15 cm radius.
- Held 1/36 locked and 3/36 with the request policy.

The limits alone (0.4 m in about 0.5 s is feasible at 1.65 m/s and 6.2 m/s²) do not explain this.
Timing and goal quality are the likely levers.

---

## WP1. Receding-horizon stop planner with a deadline guarantee (G1–G4)

**Do.** Add an opt-in base class, e.g. `DeadlineBase(RequestBase)`, flag `--base-deadline`.

1. **Replan at every new camera estimate** until a commit time. Use the cart's **measured** state
   (position, velocity), plus the commanded acceleration if available, as the initial condition.
   The end time is always `crossing_new - settle_lead`.
2. **Feasibility test.** Use the analytic minimum time to reach the goal and stop under the speed
   and acceleration limits, per axis or for the norm (see 0.2; `cart_travel_time` is a usable
   template). If that time exceeds the remaining time, shrink the goal along the line toward the
   reachable set, keeping the direction. If even "stop as fast as possible" does not finish before
   the deadline, go to step 3.
3. **Brake / abstain path.** Command a maximum-deceleration stop (bang-bang, within 6.2 m/s²) and
   mark the slot `base_abstained=1`. The arm then runs exactly as with `LockedBase` from the
   current pose. Log the reason: no crossing, infeasible goal, or deadline too close.
4. **Commit time.** Freeze the goal at `crossing - settle_lead - t_commit`, with `t_commit` derived
   from the braking time at the current speed plus one camera period, not tuned. After the commit
   time, only braking is allowed.
5. **The arm's model includes the cart.** Keep the coupled cart state in the arm filter's one-step
   prediction (`MobileCatchMPC` / plan-gated MPC). Add a unit test: with the cart decelerating at
   the limit, the predicted palm position equals the simulated one within tolerance.
6. **Unit tests.** Use a moving start state, a deadline that jumps earlier, a deadline that jumps
   later, an infeasible goal, and zero displacement. Check that the stop time is ≤ deadline, that
   speed and acceleration stay within limits on the sampled curve, and that abstention triggers
   exactly when the analytic bound says it must.

**Telemetry to log per slot:**
- measured cart speed at the true crossing (evaluator) and at the predicted deadline;
- final goal error;
- number of replans;
- abstained (yes/no) and its reason;
- displacement shortfall (requested minus achieved).

**Accept.**
- Every flag off reproduces the native fixtures.
- In the deadline replay (`runs/mobile_integration/deadline` sequences), the share of slots
  "planned stop later than the updated deadline" drops from 25/36 to 0 by construction, and the
  measured speed at the deadline is ≤ 0.02 m/s in all non-abstained slots. This is telemetry, not
  a success claim.

---

## WP2. Goal placement: target the arm's comfortable centre (G5)

**Do.** Opt-in `--base-goal {excess,center,margin}`:
- `excess` (current): move only beyond 15 cm.
- `center`: move the full offset so the predicted crossing lands on the arm's home capture point.
- `margin`: move to the closest point that leaves the crossing at least `r_in` inside the radius.
  Fix `r_in = 5 cm` a priori.

Use the WP1 feasibility shrinking for all three. Optionally, add a cheap reachability check:
solve the arm IK (existing `CatchingMPC` QP or `controllers/qp.py`) at the predicted crossing for
the planned base pose. If infeasible, prefer the closest feasible goal. That replaces the empirical
radius with a model check and needs no learning.

**Accept.** Telemetry shows how often each goal option leaves the crossing within 15 cm and 10 cm.
Catch outcomes go to WP4.

---

## WP3. Uncertainty-aware early motion (G6)

The first estimate is noisy, but waiting costs base travel time. Both options below use the
existing estimator covariance or residuals, with no learning:

1. **Hedged early start.** Start moving when the predicted displacement is significantly larger
   than its uncertainty, i.e. `|d| > k·σ_d` with `k = 2` fixed a priori, where `σ_d` comes from the
   fit (see `observation_buffer` in `two_cart_arrival_margin.py` for a template). Move toward the
   mean, scaled by `max(0, 1 - k·σ_d/|d|)`, so the cart never overshoots far on a bad early fit.
2. **Wind-aware prediction.** When `--wind-estimate` is on, the crossing used by the base must come
   from the same wind-aware estimate as the arm, not a gravity-only parabola. Check that this
   already holds and add a test.

**Accept.** Telemetry: time of first base motion relative to launch, and goal error at commit,
compared with WP1 alone, on development seeds only.

---

## WP4. Paired evaluation

Policies, all with `--wind-estimate --predictive-contact --timing fixed`:

| Policy | Flags |
| --- | --- |
| locked (arm only) | `--base-locked` |
| request (current) | `--base-request` |
| deadline | WP1 |
| deadline + goal | WP1 + best WP2 option chosen on development |
| deadline + goal + early | WP1 + WP2 + WP3 |

1. **Development:** 6 seeds × 4 wind profiles × 3 slots. Choose **one** candidate by qualified
   scheduled slots summed over all profiles (tie-break: held, then fewer components). Write the
   choice into the protocol file **before** running confirmation.
2. **Confirmation:** 12 fresh seeds × 4 profiles, candidate vs `request` and vs `locked`.
   - Primary: per-sequence exact sign test on qualified counts, all profiles pooled.
   - Secondary: per profile, held and qualified per slot (McNemar, descriptive).
3. Report calm separately. A base policy must not hurt calm catches, so a calm drop of more than
   2/36 qualified is a blocker even if strong wind improves.

**Accept.** The README has the confirmation table, the telemetry table and an explicit statement:
either "the candidate improves qualified catches in X" or "no improvement detected".

---

## WP5. Optional study: base motion during impact (velocity matching)

The arm alone reaches only about 6% of object speed at contact (`results/scanned`). Literature
catching reduces impact by moving the catcher along the object's velocity. A small, opt-in
experiment on calm and steady wind only:
- after the stop, schedule a short base motion along the predicted horizontal velocity of the
  object, starting `t_pre` before the predicted contact;
- fix `t_pre` and the speed a priori from the limits, e.g. 0.3 m/s for 80 ms, then decelerate
  within 6.2 m/s².

Report peak arm acceleration at first contact and qualified catches against WP4's candidate. This
is exploratory. Do not adopt it unless it passes the same development/confirmation procedure.
Drop it if time is short.

---

## WP6. Hand-off write-up for the teammate

1. Write `results/mobile_deadline/README.md` covering:
   - what changed (per gap G1–G6);
   - the flags;
   - the tests;
   - development and confirmation tables;
   - telemetry;
   - limitations: fixed timing, planar cart with no yaw, simulated actuators, and the 15 cm radius
     if still used.
2. Add a short section to `HANDOFF.md` §8: which flag to try, what it guarantees (planned stop
   before every updated deadline, or an explicit abstention) and what it does not (physical
   catch success, real actuators).
3. Give the list of changed files per WP and the exact commands to reproduce every table.
4. Run the full unit-test suite, `presentation/evidence/verify.py` and the default-regression
   fixtures, and paste their outputs.

**Do not** change `results/final`, `results/final_optimization` or poster numbers.
