# Mobile and fixed-arm integration map

The single-cart CLI is `presentation/code/runtime/meam517_catching.py`, `mobile_trial`.
It calls `mobile_plan_gated_confirmation.run_policy`, then `mobile_plan_gated_preshape.run_sequence`,
`continuous_front_catch.run_observed_sequence`, `rolling_reach.compare`, `contact_preview.trial`,
and finally the runtime copy of `mpc_ball_catch.run_case`.

| Component | Runtime implementation |
|---|---|
| Observer | `StudyTrack` in `experiments/rolling_success.py`, constructed in `continuous_front_catch.run_observed_sequence` |
| MPC | `PlanGatedMPC` → `MixedCatchMPC` → `IntegratedCatchMPC` → `MobileCatchMPC` → `WideCatchMPC` / `CatchingMPC` |
| Arm filter | `DeadlineArmFilter` in `controllers/deadline_arm_filter.py`, built by `rolling_reach.compare`; contact preview in `controllers/contact_preview.py` |
| Hand | `VideoHand` or `PlanGatedPreshape`, selected by CLI; preshape and closure derive from the sphere-cage hand |
| Base | `MixedBase` → `HeightAwareBase` → `ObservedBase` in `experiments/mobile_observed_catch.py` |

The simulator hands the observer `data.joint('flight').qpos[:3]`: **world-frame** positions.
The scene has world-aligned slide joints `base_x` and `base_y`, with no yaw joint. The
base controller computes world-frame goals; `MobileCatchMPC.solve` shifts the ball forecast
by the difference between the planned stopping base pose and its current pose. The kinematic
checker uses `link_base` as its workspace origin. These facts must be retained when integrating
the fixed-arm code. The base is allowed to move concurrently before settling, so fitting a
ballistic track to per-sample cart-relative coordinates would add fictitious acceleration.
Estimate in world coordinates; transform predicted points at the correct predicted base pose.
`controllers/mobile_frames.py` provides both frame transforms, including yaw for possible future
models, and a synthetic moving-cart test checks them.

`RequestBase` is opt-in. It uses the home-height crossing and clips/shortens motion using the
native cart limits, so its actual goal need not achieve the entire requested displacement. The
existing `MixedBase` deliberately keeps the cart parked for short frontal arrivals. The native
one-step arm/contact probe includes the cart's measured position, velocity and commanded
actuators; it is not an assumption that the cart has stopped. Revised forecasts can invalidate
an earlier completion deadline, so the implementation is **not certified to finish 150 ms before
every later forecast**. See the audit in `results/mobile_integration`.

Important integration differences: the runtime has its own copies of controllers and experiments,
not the same modules as the root fixed-arm final controller. Before this integration, the runtime
made deadline decisions using real `perf_counter` independently of the root `MEAM_TIMING` setting.
It now has an opt-in fixed clock, and separately records real solve durations. Runtime scoring is
a continuous sequence with release after a short hold, unlike the fixed-arm two-second hold;
the numbers should not be treated as directly comparable.
