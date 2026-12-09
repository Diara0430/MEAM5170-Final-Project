# Final optimization: changed-file guide

Changes were made without committing. This is a guide to this workflow's main additions, not a
claim that all other pre-existing uncommitted files belong to it.

- WP1: `presentation/code/runtime/meam517_catching.py`, runtime `controllers/catching_mpc.py`,
  `controllers/sphere_cage.py`, new runtime `controllers/qp.py`, `experiments/test_demo_timing.py`,
  `presentation/code/repeat_audit.py`, `presentation/code/run_integration_tests.py`,
  `presentation/code/README.md`, `results/demo_timing_optimization/` and associated `runs/`.
- WP2: `controllers/hold_compliance.py`, `controllers/hold_force_cap.py`,
  `controllers/hold_tactile_reference.py`; `experiments/mpc_ball_catch.py`, `scanned_study.py`,
  `hold_compliance_study.py`, `hold_ball_confirmation.py`, associated `analyze_hold_*.py` and
  `test_hold_*.py`; `results/hold_compliance/` and `runs/hold_compliance/`.
- WP3: `experiments/contact_model_workflow.py`, `analyze_contact_model_workflow.py`,
  `test_contact_model_workflow.py`; `results/contact_model_sensitivity/` and
  `runs/contact_model_sensitivity/`.
- WP4: `controllers/predictive_window_filter.py`; optional evaluator callback in
  `experiments/mpc_ball_catch.py`, `contact_preview.py`, `shape_catch.py`;
  `predictive_contact_diagnosis.py`, `predictive_window_study.py`, `predictive_window_timing.py`,
  `analyze_predictive_window.py`, related tests; `results/predictive_contact_diagnosis/`,
  `results/predictive_window/`, corresponding `runs/`.
- WP5: existing mobile integration implementation and evidence are documented in
  `results/mobile_integration/README.md` and `docs/base_integration_notes.md`. Arrival before
  every revised deadline remains an unresolved limitation; no new claim of completion is made.
- WP6: `experiments/final_catch.py`, `render_final.py`, `final_optimization_study.py`,
  `analyze_final_optimization.py`; `results/final_optimization/`,
  `results/final_optimization_videos/`, `results/final_optimization_figures/`,
  `runs/final_optimization/`; `README.md`, `HANDOFF.md`, `results/final/README.md`,
  `docs/report_outline.md` and this file.

Run tests and verification as described in the final report. Defaults remain unchanged and all
new policy behaviors require an explicit option. A valid tactile-reference fix was rerun after
its invalid initial actuator-limit run; both raw versions are preserved.


Additional WP5 experiment: optional cart deadline guard in `presentation/code/runtime/experiments/`
and `controllers/cart_deadline_stop.py`; `mobile_deadline_guard_study.py`,
`analyze_mobile_deadline_guard.py`, associated test, `results/mobile_deadline_guard/` and
`runs/mobile_deadline_guard/`. Independent confirmation rejected the candidate.
