# Predictive-window acceleration margin: registered protocol

After diagnostic data, one model-based candidate is fixed without optimizing trial outcomes:
the existing support/realizable pipeline, with an opt-in arm filter using a 2.5 rad/s² one-step
acceleration target within ±20 ms of the estimated object crossing the current palm capture-point
height. This uses delayed camera estimation and measured robot pose; no true object pose, contact
force or learning. It is a conservative target, not a guarantee of actual joint acceleration.
The candidate uses the same geometry selector and inertia-aware observer as `support`.

Development: 8 DEV scanned objects plus 4 original shapes, seeds 1301–1306 and all 8 throws,
paired against archived WP2 realizable rows. Six independent processes, one per seed. Fixed
decision timing; report real CPU separately. Pre-contact and control trajectories can change once
inside the window, so only launch and noisy-observation generation are paired, not full states.

Candidate and parameters are fixed before inspecting the development outcomes. Confirm once on
8 held-out TEST scanned objects plus the original shapes, seeds 844101–844106, all 8 throws,
paired baseline and candidate. These six seeds were searched for isolated numeric tokens in all
`results/` CSV, JSON and Markdown files on 2026-12-07; none were found. Ball is not included in
this object-controller experiment; it uses a different hand controller and requires a separate
validation. No retuning after confirmation. Report held and qualified with exact paired McNemar
and discordant counts; do not adopt if confirmation does not show an improvement or loses held
significantly. Small p-values alone are not sufficient for a claim because repeated geometries
and multiple comparisons can induce dependence.

Timing note: the existing `median_qp_cpu_ms` / `p95_qp_cpu_ms` columns call a
`perf_counter` timer and therefore measure elapsed wall time despite their names; they must not
be presented as process CPU. Actual process CPU per solve is measured separately.
