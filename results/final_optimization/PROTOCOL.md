# Final optimization evaluation protocol

Frozen before this evaluation: seeds 960201–960206, searched for isolated numeric tokens in all
`results/` CSV, JSON and Markdown files on 2026-12-07 with no matches. Six processes, one seed
per process; eight throws each. Cases are generated once per task and seed and used in both
information settings. Four original shapes, eight held-out TEST scanned objects, and ball in
calm, steady, gust and strong wind yield 16 tasks × 6 seeds × 8 throws × 2 settings = 1,536 runs.

Object policy: the separately confirmed opt-in `predictive_tight25`; ball: existing final ball
controller. Realizable uses predictive contact, 20 ms contact signal delay, blind hand; upper
bound uses true simulator object/contact information, zero delay and unblinded hand. These are
information-setting comparisons and may use different controller paths; do not interpret them
as an isolated estimate of the window-margin effect. The fixed, original `support` remains the
default CLI choice and its paired effects were evaluated in `results/predictive_window/`.

Record held, qualified, contacted, floor/relative drift where available, actual peak joint
acceleration and per-solve timing. Decision clock fixed; separate actual process CPU and wall time
for outer MPC solves. Any missing or unlaunched case is reported, not dropped. Simulation assumes
known object models, calibrated-free MuJoCo soft contacts, delayed noisy position and object pose,
and model-based controllers. Mobile base timing and wind experiments remain separately reported
in `results/mobile_integration/`; no mobile benefit is inferred from fixed-base outcomes.

A CLI smoke run of the already fixed candidate on seed 960201 / box / case 0 was run before
launching this registered sweep; no parameters were changed afterward. The same case is rerun
within the checkpointed evaluation.
