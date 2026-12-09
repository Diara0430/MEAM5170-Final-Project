# Single-cart wind and predictive-contact integration

## What was implemented

The single-cart presentation runtime now supports opt-in wind-gated trajectory estimation and an 80 mm bounded terminal-error fallback (`--wind-estimate`), a model-predicted contact with a 20 ms delayed hand-contact signal and blind hand (`--predictive-contact`), an empirical-radius base target (`--base-request`), a locked-cart reference (`--base-locked`), and deterministic decision timing (`--timing fixed` or `MEAM_TIMING=fixed`). The default remains the existing measured-timing mobile policy. The wind environment is selected independently with `--wind-profile calm|steady|gust|strong`. The controller sees delayed noisy position estimates, not the true wind.

The camera and flight fit operate in the world frame. `MobileCatchMPC` translates the forecast into the frame associated with the planned stopped base. The scene has two world-aligned slide joints and no cart yaw. Its one-step contact model contains the measured cart state and commanded cart actuation; it does not freeze the cart artificially. The reference base request uses the excess of the predicted home-height crossing offset over 0.15 m, while the native cart controller limits travel and speed. The 15 cm boundary came from the fixed-arm study and is **not validated as an exact mobile-arm reachable set**. The existing short-frontal mode keeps the cart parked; the present cohort contains only descending-arc classifications and does not validate frontal catches.

The request trajectory initially targets completion 0.15 s before the predicted crossing. **This does not guarantee the cart is stationary by every subsequently revised forecast deadline**, nor does limiting the goal to a dynamically feasible partial move prove the full requested displacement was achieved. The empirical deadline audit below exposes this limitation. Do not present the cart deadline requirement as fully satisfied.

## Registered protocol

The complete plan and corrections are in `MOBILE_EXPERIMENT_PLAN.md`. Development used seeds 44001–44006, with five policies and four wind profiles. Confirmation used previously selected fresh seeds 45201–45212 and compared the development-selected `wind` policy with native. Every seed/profile/policy scheduled three continuous throws (18 development slots and 36 confirmation slots per profile/policy); unlaunched slots count as failures. The four profiles use identical seed-dependent throws and noise within each pair, and the same deterministic environment force within each seed/slot/profile. No learning was used.

Two early runs exposed implementation problems and were invalidated before final conclusions: a height mismatch and an internal tactile-plan wall-clock timeout. Those raw records are retained in `runs/mobile_integration/development_v1`, `development_v2`, and the interrupted confirmation folders. The final development and confirmation use the corrected fixed decision clock. A subsequent audit-only change added physical crossing offsets; an exact fixed-mode comparison verified the pre-existing state and outcome fields were unchanged. Frontal fallback handling was later corrected and unit-tested, but no frontal results are claimed here. In earlier raw files the `decision_source` string may say `measured` even though fixed timing controlled decisions; `overrun` is the actual decision and `measured_overrun` is the separately measured wall-time flag.

## Development: five candidate policies

Values are held / qualified out of 18 scheduled slots per profile. Native achieved 30 qualified and 40 held of 72 scheduled slots across profiles. Wind achieved 28 / 37; predictive contact 24 / 36; request alone 4 / 12; all combined 14 / 19. Thus **no tested candidate improved the overall development score**. The pre-registered rule nevertheless selected `wind` as the highest-scoring non-native candidate for independent confirmation; this is not evidence of a development improvement. Per-profile results and discordant counts are in `runs/mobile_integration/development/summary.csv` and `paired.csv`.

## Independent confirmation

| Wind | Native held | Wind held | Native qualified | Wind qualified | Qualified discordant native-only / wind-only | Exact McNemar p |
|---|---:|---:|---:|---:|---:|---:|
| Calm | 35/36 | 35/36 | 34/36 | 34/36 | 0 / 0 | 1.0000 |
| Steady | 19/36 | 21/36 | 9/36 | 21/36 | 3 / 15 | 0.0075 |
| Gust | 12/36 | 14/36 | 7/36 | 6/36 | 5 / 4 | 1.0000 |
| Strong | 1/36 | 3/36 | 0/36 | 2/36 | 0 / 2 | 0.5000 |

Steady-wind qualified outcomes improved in this cohort, including a change in how many later slots were physically launched (25 native versus 32 wind). The exact per-slot McNemar calculation assumes independent pairs; three slots share a continuous sequence and are dependent, so its p value is **descriptive**, not a valid sequence-independent significance claim. Profiles/outcomes are multiple comparisons and no multiplicity correction is applied. Gust and strong-wind differences do not establish an improvement. A separate sequence-level replication is needed before a general claim.

![Confirmation outcomes](confirmation_outcomes.png)

## Strong wind: arm-only versus cart request

On the same 36 scheduled slots from the confirmation seeds, the actively held cart (`locked`) touched 1, held 1 and qualified 1. The combined wind + predictive contact + base-request policy touched 10, held 3 and qualified 1. Exact paired McNemar p values were 0.625 for held and 1.0 for qualified. On free-flight home-height crossings where a pre-contact physical offset was available, 0/35 locked and 3/32 request observations were inside the empirical 15 cm radius. This radius check uses evaluator ground truth solely for scoring. Missing crossings include prior contacts; it is not an inverse-kinematics or dynamic-reachability certificate, and the two denominators differ. The held-cart reference is a position-controlled cart, not a physically welded base.

An additional replay with identical conditions logged cart speed and target timing. All 12 rerun sequences reproduced every prior non-telemetry outcome/state field. At the first logged frame at or after each estimate's `crossing - 0.15 s`, 32/36 shots had measured cart speed at most 0.02 m/s. All 36 were within 1 cm of the **commanded** cart goal at that sample; some goals were shortened by feasibility limits. In 25/36 shots, at least one later estimate made the existing planned stop later than the revised deadline. Frames occur at camera cadence, the threshold is a diagnostic rather than a formal physical guarantee, and the observation can be after the requested deadline. See `runs/mobile_integration/deadline/deadline_audit.csv`. These data show the requested deadline is not yet reliably met.

## Timings, tests and limitations

The simulation used Python 3.14.7, MuJoCo 3.14.0, NumPy 2.5.3, SciPy 1.18.1 and OSQP 1.1.3, with one BLAS thread and parallel seed groups. MPC wall and process CPU times are recorded per solve in raw JSON. On this Windows machine process CPU readings were quantized at about 15.625 ms; the confirmation wall medians were about 20.26 ms native and 20.35 ms wind, with p95 about 29.25 and 32.57 ms respectively under parallel load. Fixed mode does not reject slow calculations, so these results **do not establish 20 ms real-time feasibility**. Re-measure in isolation on target hardware.

The root `experiments/test_*.py` suite passed 209 tests and `presentation/evidence/verify.py` verified its four archived CSVs. `python presentation/code/run_integration_tests.py` runs 12 integration unit tests plus two newly captured fixed-decision default-off regression fixtures. Those fixtures reproduced exactly; they are not the old live-deadline archives. The archived single-cart experiments used real deadlines and their exact numerical outputs cannot be guaranteed on another machine, so those historical fixtures were not claimed to reproduce bit for bit.

Other limits: known geometry and simulated contact/softness; no perception occlusion study or hardware test; only three early launch slots per continuous sequence; no hard proof of workspace reachability or physical arrival before changing deadlines; predictive contact and no-force-feedback results cannot be isolated from the several correlated changes within the combined policy. The next engineering priority is a causal, speed-limited base planner with explicit feasibility/abstention and recorded stop-before-contact evidence, followed by a pre-registered fresh sequence-level evaluation.

## Reproduce

From the repository root, with the established MuJoCo environment:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python presentation/code/run.py mobile --seed 45201 --shots 3 --timing fixed --wind-profile steady --wind-estimate --integration-audit --output runs/example_mobile.json
python presentation/code/run_integration_tests.py
python -m unittest discover -s experiments -p 'test_*.py'
python presentation/evidence/verify.py
```

The registered runners `run_mobile_integration.py`, `analyze_mobile_integration.py` and `audit_mobile_deadline.py` use `runs/mobile_integration/` and resume existing matching files. Change the output location or preserve existing runs before re-running a study. `trials.csv` lists all scheduled slots, including unlaunched ones; individual JSON records include every base request and every solve time.
