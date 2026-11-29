# Contact-gated proximal torque softening

## Experimental controller

This opt-in experiment keeps the existing middle/ring and thumb final closure references. For proximal joints `hand/5` and `hand/9`, after the previous completed simulation step reports that the corresponding digit is loaded (existing 0.02 N contact threshold), and during the first 180 ms after the close command, it softens positive closing actuator torque reference toward 0.35 N m. It mixes in over 10 ms and fades out over 40 ms; a residual effect may persist after contact disappears or the 180 ms window ends. Opening torque is not capped by this rule. The nominal controller continues to handle the rest of the hand. The `shadow` controller computes the same gating and requested change but does not apply it.

For the scene's position actuators the reference calculation uses `tau = kp*(target-q)-kd*v`, then converts the mixed torque reference back into a position command and applies the existing control-range limits. The recorded `softening_max_requested_reduction_Nm` is a change to the **unclipped reference calculation**, not a measured joint or contact force. A 0.35 N m reference cap does not constrain impact force, guarantee a torque/rate bound during transitions, remove momentum already present, or certify real hardware. Actual simulated generalized actuator torque is recorded from `qfrc_actuator` at the two joint DOFs; the raw position-servo `actuator_force` can be larger before the model's joint-level force limit and is not reported as the applied joint torque.

This is an experimental controller. It reads ideal completed-step simulation contacts and robot state; the inherited nominal support detector also uses the simulator's object center for opposition. This is not a real tactile pipeline and no real-time deadline or hardware safety certification has been established. The controller's own execution time is not separately benchmarked. No default controller is changed and no machine learning is used.

## Fixed-arm contact fixture

To isolate the hand when active interception frequently failed to produce an accepted plan, a separate diagnostic holds the arm at its initial reference and throws rotating cuboids toward it. It does **not** test prediction, active reachability, MPC interception, or moving-arm cushioning. The launch and nominal arrival in this fixture are known to the simulator. Seeds 1451 and 1452, eight near fixture launches each, give 16 distinct throws. Every original trial made hand contact; for each, original, shadow and active runs were compared. At first contact the recorded `qpos`, `qvel`, `act` and `ctrl` arrays matched to 1e-9 or better; maximum observed difference was zero. This check does not cover all MuJoCo solver internals.

| Fixed-arm condition | Original | Shadow | Active softening |
| --- | ---: | ---: | ---: |
| Retained for the existing two-second criterion | 12/16 | 12/16 | 11/16 |
| Retained and arm-limit qualified | 3/16 | 3/16 | 3/16 |

Relative to shadow, active had **one retention gain and two losses**. It issued a nonzero modified command in 15/16 cases. In the 80–200 ms interval the peak object velocity relative to the palm in the direction opposite the incoming motion was lower in 13/16 pairs, higher in 2 and equal within 1e-6 m/s in 1; median active-minus-shadow change was -0.0253 m/s. This is a relative-velocity diagnostic, not a restitution coefficient or proof that all rebounds are solved. The first-100-ms summed normal contact-load peak changed by a median -0.52 N; simulated impact loads are not calibrated hardware measurements and the cap cannot affect the first contact instant retroactively.

For the active branch, the two monitored joint DOFs were at full softening mix for 1,082 combined joint-steps within 200 ms after first contact; no sampled `qfrc_actuator` exceeded +0.35 N m by more than 1e-6 N m at those full-mix steps. This is a conditional check only: it excludes initial activation, fade-out, unloaded periods and later time, and says nothing about contact forces. Shadow did not apply commands; in the same full-mix diagnostic, 1,114 of 1,199 joint-steps were above the cap. Early time-window extrema in `trials.csv` may still equal the model's 0.95 N m joint limit.

![Fixed-arm fixture outcomes](fixture/analysis/summary.png)

Shadow and original had identical held and qualified counts; small differences in continuous outcomes still occur. The fixture is a targeted test of the hand and cannot establish active interception success or an overall improvement in safety. Failure traces, all outcomes and complete paired differences are in `fixture/trials.csv`, `fixture/analysis/pairs.csv`, and `fixture/analysis/summary.csv`.

## Rolling-interception check

Two separate fresh sets used seeds 1441–1442, cases 0–2, and seeds 1443–1444, cases 3–5; both normal and noisy observer profiles. This is 12 physical throws and 24 launch/profile captures. Only **two** captures (both normal profile) accepted a plan and had a contact for matched replays; all 22 unaccepted captures are retained in the raw CSVs. Planner overruns and lack of a timely feasible plan affected these results; these counts do not distinguish all causes of nonacceptance. In the two accepted captures, first-contact `qpos`, `qvel`, `act` and `ctrl` matched the captured run to 1e-9 or better across all original/shadow/active replays. One capture was held by both shadow and active, and one by neither. This is far too little evidence for an active-interception claim. In one failed case shadow and original also diverged substantially after matching, highlighting post-contact control/deadline confounding.

The rolling replays restore captured planner results and actuator commands through first contact; the later arm filter uses live feedback and measured deadlines, with freshly initialized tracker internals. Per-group ideal simulated force, friction indicators and contact states are in `rolling_a/frames.csv` and `rolling_b/frames.csv`. The contact friction ratio is not a direct slip measurement. Refer to the rolling `trials.csv` and `analysis/pairs.csv` files for rejected plans, all holds, qualification, gate and physical joint-torque diagnostics.

## Watch and reproduce

The following command runs the fixed-arm fixture, verifies matching first-contact states, then cycles original, shadow and active from memory. It creates no video file and labels each segment in the terminal:

```powershell
python -m experiments.view_early_softening_fixture --seed 1452 --case 4 --policy all --speed 0.25
```

This example was held by shadow but not active in the saved fixture; it illustrates a regression, not a best case. The window shows motion only, not force vectors. A separate rolling viewer is available as `python -m experiments.view_early_softening --seed 1431 --case 0 --profile normal --policy all --speed 0.25`; it records a new baseline and may stop if no plan is accepted. Different runs can vary with deadline scheduling.

From the repository root in the project environment:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python -m experiments.early_softening_fixture --seeds 1451 1452 --cases 0 1 2 3 4 5 6 7 --output-dir runs/early_softening_fixture
python -m experiments.analyze_early_softening_fixture --input runs/early_softening_fixture/trials.csv --output-dir runs/early_softening_fixture/analysis
python -m experiments.early_softening_study --seeds 1441 1442 --cases 0 1 2 --profiles normal noisy --output-dir runs/early_softening_rolling
python -m experiments.analyze_early_softening --runs runs/early_softening_rolling --output-dir runs/early_softening_rolling/analysis
```

The fixture script gained an optional in-memory viewer callback after the validation run; ordinary experiments do not supply it. A developer smoke test exercises the real parent closure as well as gating and shadow no-op behavior.

## Next

Investigate the two fixture regressions with per-digit relative tangential velocity, normal force and contact persistence, and revise recovery so softening does not compromise support. Separately diagnose why rolling MPC captures are rarely accepted before making claims about whole-system improvement. Re-evaluate any adjustment with fresh, matched launches, shadow control, real computation time and physical joint constraints.
