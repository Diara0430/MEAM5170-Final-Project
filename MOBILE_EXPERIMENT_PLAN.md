# Mobile integration paired experiment (registered before development runs)

- Development seeds: 44001–44006; confirmation seeds: 45001–45012. A repository text search found no previous uses of these seeds. Confirmation seeds are frozen before the development outcomes are examined.
- Four wind profiles: calm, steady, gust, strong. The same seed, slot and profile define launch geometry, camera noise and deterministic wind in all policies.
- Three scheduled native single-cart slots per seed/profile/policy. A physical cadence failure or unlaunched slot counts as zero for scheduled-slot outcomes; retain the reason. This cohort is a small first evaluation and does not represent all 13 native slots.
- Five development policies, independently toggled: native; wind-gated estimate plus 80 mm QP fallback; predictive contact plus 20 ms delayed contact and blind hand; radius-based base request; all three components together. All use fixed decision timing. The native baseline uses the same environmental disturbance as its paired alternatives.
- Select a non-baseline policy on development data by highest number of qualified scheduled slots across the four profiles; use held scheduled slots as the first tie-breaker, then choose fewer enabled components, then the listed policy order. Compare that policy and native once on the 12 confirmation seeds, all profiles. Report if no policy beats native; do not claim an improvement when it does not.
- Run a separate fixed-decision arm-only (`--base-locked`) comparison against the all-components base-request policy under strong wind for the confirmation seeds. Report both scheduled-slot outcomes and request/realized movement telemetry. A geometric prediction that the goal lies inside the empirical 0.15 m arm radius is not proof of dynamic reachability; report it separately from an actually executed qualified catch.
- Use exact two-sided McNemar tests on paired per-slot held and qualified outcomes, by profile. Continuous slots within a sequence are not independent, so p-values have an independence limitation; report full counts and do not imply sequence-level independence.
- The short frontal flights can have nominal durations below `wind_for`'s 0.3 s minimum; use 0.300001 s only for the force-profile normalization in those cases, while recording the original launch. A short gust that starts after contact may have little or no effect.
- `solver_times` contains actual process CPU and wall time, including diagnostics; fixed decisions do not enforce real deadlines. CPU timings under parallel load do not demonstrate real-time performance.

## Correction before final development and confirmation

The first development implementation inherited the mobile controller's variable-height crossing,
which did not match `base_request`'s home-height crossing. It was corrected to use the home height
and reject a revised plan whose planned stop violates the updated 150 ms lead. The first development
run and an interrupted, partially executed confirmation are retained as `development_v1` and
`confirmation_interrupted`, not used for the final study. All development policies are rerun on
the same development seeds. Before seeing the corrected development outcomes, fresh confirmation
seeds 45101–45112 are frozen for the candidate and strong-wind comparisons. No outcomes from the
interrupted confirmation are used for selection.

## Fixed-timing correction

An additional wall-clock timeout was found in `TactileSphereMixin.plan`: it could reject a
hand-planner result even when the rest of the controller used fixed timing. The decision is now
fixed under `--timing fixed`, while wall time remains recorded. The resulting earlier development
and partially executed confirmation are preserved as `development_v2` and `confirmation_v2_interrupted`;
neither is used for selection or final claims. Development is rerun after the correction. Before
inspecting its outcome, fresh confirmation seeds 45201–45212 are fixed for the final study.

After the final development run, a diagnostic-only interpolation was added for the physical
horizontal ball-to-home offset when the ball descends through home height. A paired fixed-timing
fixture verified that all previously recorded control/outcome fields were unchanged. The
confirmation and locked-base cohorts include this additional diagnostic; development records do not.
All observed development/confirmation shots were classified as arcs. After confirmation, the
optional fallback was extended to handle a frontal-mode catch with no cart goal, using the
front-specific orientation; this does not affect the completed arc cohort and is unit-tested only.
The solver's recorded `decision_source` string was also corrected from `measured` to `fixed` for
fixed-mode calls. Earlier raw files contain the old label, but their `overrun` decisions were
fixed and `measured_overrun` separately records wall-clock overruns.
