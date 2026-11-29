# Contact tangential motion and rolling-planner timing audit

## Scope

This is a diagnostic follow-up to `results/early_softening`; it does not modify the hand controller, arm controller, object friction, or physics parameters. It studies the two previously observed fixed-arm retention regressions (seed 1452 cases 4 and 5) and one previously observed retention gain (seed 1452 case 1), then independently records rolling-planner solver timings on new launches. No machine learning is used.

## Contact-point motion audit

Each selected case re-runs the fixed-arm fixture with `shadow` and `active` finger-softening controllers. The fixture uses a known simulation launch and a stationary arm reference; it is not an active-interception benchmark. The two runs' first-contact `qpos`, `qvel`, `act` and `ctrl` arrays were equal within 1e-9 (observed maximum difference zero). This does not certify that every MuJoCo solver-internal state matches. The three cases were selected because their outcomes were already known, and are **not independent evidence of a general improvement or regression rate**.

At each physical step, for each loaded hand-object contact with normal force at least 0.02 N, the logger uses the object and hand point Jacobians and the saved pre-step generalized velocity to calculate the relative velocity at the solver's contact point. The component perpendicular to the contact normal is reported as instantaneous **tangential relative speed**. For a finger or palm with multiple loaded contacts, the reported speed is weighted by their normal forces; max per-contact speed is also recorded. The contact location can change between steps: the numbers are not the tracked displacement of one material point. Compliance, contact discretization and solver behavior can produce relative motion even in an intended sticking contact. Friction-force ratio is logged when normal load is at least 0.1 N; neither it nor nonzero tangential speed alone proves real-world sliding.

The force and contact/Jacobian sample correspond to the just-solved physics step, while velocity is its saved pre-step state. The first finger-contact gap and 25 mm palm-relative drift events are recorded from the completed post-step frame, so event timestamps may differ by one 2 ms simulation step. Detailed contact motion is calculated every step; `contact/frames.csv` stores 10 ms samples plus loaded-group changes. In `contact/analysis/group_windows.csv`, summary values use only common 10 ms samples. A missing value means no loaded contact for that group, **not zero tangential speed**. Group friction, force, and object-center information are simulator diagnostics, not sensor validation or evidence of force closure.

| Case | Shadow outcome | Active outcome | First event in active rerun | Maximum palm-relative drift |
| --- | --- | --- | --- | ---: |
| 1452/1 | failed | held | no finger gap or >25 mm drift recorded after settling | 17.83 mm |
| 1452/4 | held | failed | drift >25 mm at 558 ms; no finger-contact gap recorded | 28.05 mm |
| 1452/5 | held | failed | drift >25 mm at 404 ms, then finger-contact gap at 440 ms | 48.89 mm |

Times are relative to first contact; drift is the existing maximum object displacement relative to the palm after the 300 ms settling point. No floor event was recorded in these reruns. For case 4 during the 300–800 ms window, the middle finger was loaded at all 50 common samples in both branches: its median normal load was 19.51 N shadow versus 18.23 N active, and its force-weighted tangential speed median was 3.76 versus 5.14 mm/s. In case 5, the middle-finger medians were 13.43 versus 11.65 N, and 1.14 versus 3.39 mm/s, considering each branch's loaded samples; 48 common samples had both branches loaded. These numbers describe the simulated contacts; they do not isolate a causal mechanism, demonstrate the direction of material slip, or replace a full contact-wrench and retention analysis.

![Contact motion for seed 1452 case 4](contact/analysis/case_1452_4.png)

The purple line is the first recorded >25 mm drift event; the red line, where present, is the first raw finger-contact gap after 300 ms. Dashed gray marks the beginning of the holding period. Both force and tangential speed axes use symmetric-log scales with zero retained. `contact/analysis/pairs.csv` contains all three outcomes and event times; `group_windows.csv` preserves sample counts, loaded fractions, normal load and conditional speed statistics. Plots for all three cases and the raw saved frames are also in `contact/`.

## Rolling planner audit

Seeds 1471 and 1472, cases 0–3, both normal and noisy observation profiles: eight physical throws and 16 launch/profile runs. These are new samples, not exact reruns of the earlier 24 failed/accepted softening captures. The usual deadline-driven rolling controller is retained. Every planner call logs reported solver wall time, candidate count, whether a plan was returned, and whether its 20 ms deadline was missed; logged call/overrun totals and deadline decisions are checked against the trial result. A returned plan is not necessarily ultimately applied, and the recorded solve time excludes any work outside the planner's own timer, such as full sensor, communication and actuator delays. Recording and OS scheduling can change timing; this is not real-time certification.

Fifteen of 16 captures applied a plan. The one unaccepted capture was seed 1471 case 2 with noisy observations: its 12 returned plans all missed the deadline. Across 714 solver ticks, 466 exceeded 20 ms. Of 538 ticks that returned a plan, 406 were late and 132 on time. The pooled median reported solve time was 25.93 ms and P90 was 41.20 ms. Multiple ticks belong to each throw and are not independent trials. A run can still be accepted despite many late ticks if at least one usable plan is applied before contact. These observations motivate profiling and deadline-aware optimization, but do not establish why the earlier 22/24 softening captures lacked accepted plans, because per-tick logs were not saved for those runs.

![Rolling planner timing](planner/analysis/summary.png)

`planner/trials.csv` retains every capture and its category; `planner/ticks.csv` contains every captured solve. `planner/analysis/summary.csv` separates profiles. `no_returned_plan` means the policy returned no plan, not necessarily that every mathematical candidate was infeasible; `ontime_plan_not_applied` deliberately does not guess why a returned plan was not ultimately applied.

## Reproduce and view

From the repository root in the project environment:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python -m experiments.contact_tangential_audit --seeds 1452 --cases 1 4 5 --output-dir runs/contact_motion
python -m experiments.analyze_contact_tangential --runs runs/contact_motion --output-dir runs/contact_motion/analysis
python -m experiments.planner_tick_audit --seeds 1471 1472 --cases 0 1 2 3 --profiles normal noisy --output-dir runs/planner_ticks
python -m experiments.analyze_planner_ticks --runs runs/planner_ticks --output-dir runs/planner_ticks/analysis
```

To observe the case 4 fixture without saving video:

```powershell
python -m experiments.view_early_softening_fixture --seed 1452 --case 4 --policy all --speed 0.25
```

The window shows physical motion, not contact arrows or force curves. The next steps are to test an explicitly bounded support-recovery strategy with separate shadow and active conditions, and profile planner subcomponents before modifying deadlines or candidate counts. Both changes need fresh matched trials, exact handling of missed plans and joint constraints, and explicit tangential contact-motion and retention measures.
