# Report outline: model-based robotic catching

## Problem and scope

Intercept and retain a moving ball or known rigid object using a seven-axis arm and dexterous hand.
Distinguish `held` (retention, drift and contact criteria) from `qualified` (held plus joint and
force constraints). This is simulation, not a hardware result. Known geometry, mass and inertia,
motion-capture-grade orientation estimates and soft whole-hand contact are assumptions.

## Method

Delayed noisy observations feed model-based trajectory and pose prediction. Rolling MPC chooses an
intercept with a bounded fallback; the ball wind estimator estimates disturbances rather than
reading true wind. A one-step arm filter uses predictive contact, with a 20 ms delayed hand contact
signal and no hand contact-force input in the realizable setting. The object hand starts closing
before predicted arrival; the ball uses its own cage controller. See [final controller](../experiments/final_catch.py)
and [perception audit](../results/perception_audit/README.md).

An opt-in object controller tightens the arm's predicted acceleration target near the estimated
height crossing; this is not a physical guarantee. See [controller](../controllers/predictive_window_filter.py)
and [confirmation](../results/predictive_window/README.md). No machine learning is used.
The optional mobile cart has wind estimation and a base request, but does not yet guarantee
physical arrival before every revised deadline or an exact reachable set. See
[mobile integration](../results/mobile_integration/README.md).

## Experiments and protocol

Use fixed decision timing and paired throws/noise; report actual process CPU separately. State
sample sizes, seed cohorts, development versus held-out confirmation and McNemar discordances.
Fixed timing is not a real-time guarantee. The realizable configuration must be separated from
the simulator-truth upper bound. Final evaluation provenance: [protocol](../results/final_optimization/PROTOCOL.md),
[individual records](../runs/final_optimization/) and [summary](../results/final_optimization/summary.csv).
Repeated object families and seed structure limit naive per-throw independence assumptions.

## Results and ablations

- Report held and qualified by shape, TEST scan and wind profile with denominators from the final table.
- Compare the predictive-window candidate with its paired baseline, including the original-shape
  held decrease: [development and confirmation](../results/predictive_window/README.md).
- Lower hand gains had no convincing confirmation improvement; torque capping reduced retention;
  ideal tactile feedback did not improve aggregate outcomes: [hold compliance](../results/hold_compliance/README.md).
- First-contact prediction diagnostics are exploratory associations, not causal proof:
  [diagnosis](../results/predictive_contact_diagnosis/README.md).
- Contact solver, friction and material choices affect outcomes. Harder contact and the smaller
  timestep were changed together: [sensitivity](../results/contact_model_sensitivity/README.md).
- Strong-wind mobile request did not demonstrate a clear held or qualified improvement over a locked
  cart; the 15 cm radius is an empirical proxy: [mobile results](../results/mobile_integration/README.md).

## Limitations and future work

Calibrate soft contact via pad/object drop tests at multiple speeds and separate friction tests;
validate held-out speeds: [calibration procedure](../results/contact_model_sensitivity/README.md).
Model actuation delays, occlusion, uncertain geometry and friction, actuator saturation and real-time
worst-case performance. Validate retaining force and slip on hardware; simulated loads are not
calibrated measurements. Improve base feasibility, braking and abstention for revised deadlines,
then perform fresh sequence-level trials.


移动底座截止保护的独立确认表明，过早弃权会降低抓取；保留负面结果而不采用：
[底座保护实验](../results/mobile_deadline_guard/README.md)。
