# Receding cart replanning (opt-in `--base-replan`)

## Problem

The native cart controller in the team runtime (`ObservedBase` / `MixedBase`) plans one
rest-to-rest quintic to a stopped goal, ending 0.09 s before the predicted crossing. It allows
**one** revision, and that revision keeps the **original end time**. When later camera estimates
move the crossing (wind makes this common), the cart is either aimed at an old point or stops
after the updated deadline. The earlier `--base-deadline-guard` reacted by cancelling the catch,
which lost catches ([mobile_deadline_guard](../mobile_deadline_guard/README.md)).

## Method (course: receding-horizon MPC; online trajectory generation)

`presentation/code/runtime/experiments/mobile_replan_base.py`, class `ReplanBase(MixedBase)`.

The first plan, goal rule and height bands are unchanged from native. Then, at every fresh camera
estimate until 0.25 s before the predicted crossing (at most one replan per 40 ms):

1. Plan a quintic from the current reference position, velocity and acceleration, so the command
   stays continuous. The goal is the native goal for the **updated** forecast, stopping at the
   **updated** `crossing - 0.09 s`.
2. If that violates 1.65 m/s or 6.2 m/s², move the goal toward the natural stopping point of the
   current motion. Bisection is valid because the quintic's velocity and acceleration are affine in
   the goal, so the feasible goals on the segment form an interval.
3. If even that is infeasible, keep the current plan. The catch is **never cancelled**; at worst
   the behaviour is native.

Constants were fixed before any run ([PROTOCOL.md](PROTOCOL.md)). There is no learning and no
tuning on outcomes. Default behaviour is unchanged: with the flag off, the output of fixture 18891
is byte-identical before and after the change in the same environment.

This is the receding-horizon idea of online trajectory generation from an arbitrary state
(Kröger's Reflexxes; Ruckig, [arXiv 2105.04830](https://arxiv.org/abs/2105.04830)), here with the
cart's existing quintic and limits instead of a new library.

## Results

Baseline: the native cart with `--wind-estimate` (the policy confirmed in
[mobile_integration](../mobile_integration/README.md)). Candidate: the same plus `--base-replan`.
Fixed decision timing; three continuous shots per sequence; unlaunched slots count as failures.

**Development** (seeds 47001–47006, 18 slots per wind): qualified 26 → 42, held 34 → 56.
Per-sequence qualified was better in 13 sequences and worse in 2 (sign test p = 0.0074). No
parameter was changed afterwards.

**Confirmation** (fresh seeds 47101–47112, 36 slots per wind):

| Wind | Native held | Replan held | Native qualified | Replan qualified | Qualified native-only / replan-only | McNemar p |
|---|---:|---:|---:|---:|---:|---:|
| Calm | 35/36 | 36/36 | 32/36 | 35/36 | 0 / 3 | 0.25 |
| Steady | 24/36 | 27/36 | 20/36 | 23/36 | 5 / 8 | 0.58 |
| Gust | 15/36 | 25/36 | 6/36 | 11/36 | 1 / 6 | 0.13 |
| Strong | 1/36 | 16/36 | 1/36 | 13/36 | 0 / 12 | 0.0005 |
| **All** | **75/144** | **104/144** | **59/144** | **82/144** | | |

- **Primary test** (pre-registered): per-sequence qualified was better in 20 of 48 sequences and
  worse in 3. Exact sign test p = 0.0005.
- **Calm-safety rule:** calm qualified did not drop (32 → 35).
- **Outcome:** the candidate meets the adoption rule as an **opt-in recommendation**. The default
  is not changed; that is the teammate's decision.

The largest gain is in strong wind: 1 → 13 qualified, 1 → 16 held. The fixed-base arm alone
contacted 0/48 in strong wind ([final_optimization](../final_optimization/README.md)), so the base
now does the job it is there for.

Telemetry over all runs:
- Launched slots: 205/216 replan vs 204/216 native.
- Maximum measured cart speed: 1.655 vs 1.612 m/s. The planner limit is 1.65 m/s with a 5 mm/s
  sampling tolerance; the measured peak is 0.3% above the nominal limit.
- Median cart travel: 0.51 vs 0.54 m.
- Median peak arm acceleration: 3.80 vs 3.79 rad/s².

## Limitations

- Per-slot p values are descriptive: the three slots in a sequence are dependent. The primary
  test is per sequence.
- This is one simulated planar cart without yaw, with simulated position actuators. The stop is a
  property of the reference trajectory; physical stopping by each deadline is not separately
  logged here.
- Environment: osqp 1.1.3 instead of the pinned 1.0.0, which has no Python 3.14 package. Outcomes
  of the archived default fixture are identical and floats differ at about 1e-9. Both policies
  were run in the same environment, so the pairing is exact.
- Short frontal flights keep the native parked-cart behaviour.
- No learning.

## Reproduce

```powershell
python -m experiments.mobile_replan_study --seeds 47001 47002 47003 47004 47005 47006 --output runs/mobile_replan/development
python -m experiments.mobile_replan_study --seeds 47101 47102 47103 47104 47105 47106 47107 47108 47109 47110 47111 47112 --output runs/mobile_replan/confirmation
python presentation/code/run.py --repo-root . mobile --seed 47101 --shots 3 --timing fixed --wind-profile strong --wind-estimate --base-replan --output runs/example.json
```

Unit tests: `experiments/test_mobile_replan_base.py` in the runtime. They cover deadline moving
earlier, infeasible goal shrinking, the commit window and stale estimates, and command continuity.
