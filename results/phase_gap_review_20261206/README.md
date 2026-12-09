# Finger-contact gap and planner-timing review — 2026-12-06

This is a retrospective audit of 64 replay branches (32 ideal timing, 32 measured timing) from `results/phase_timing_comparison_20261206`. The two modes contain independent captures; the four policy branches within each capture share the recorded first-contact state but not necessarily all internal simulator state. No simulation, controller, or official score was changed. These are 16 captures with four branches each, not 64 independent launches or an estimate of general catch success.

The archived phase experiment writes contact samples every 10 ms and also on every change of raw finger contact or floor state. `analyze_phase_gaps.py` reconstructs those discrete states on the 2 ms physics grid, validates sample intervals, and checks the reconstructed zero-tolerance held score against the recorded score. All 64 strict scores matched. As an additional check, reconstructed states in the ideal 21041/1 case matched all 1001 dense hold-window samples for each of four policies, from a separately instrumented rerun. This validation assumes the archived change-preserving logging contract; raw contact is a simulator geometry/contact signal, not a physical tactile sensor.

| Mode / policy | Strict held | Hypothetical held allowing <=4 ms gap | Drift >25 mm |
| --- | ---: | ---: | ---: |
| Ideal original | 8/8 | 8/8 | 0 |
| Ideal original repeat | 8/8 | 8/8 | 0 |
| Ideal shadow | 8/8 | 8/8 | 0 |
| Ideal active | 7/8 | 8/8 | 0 |
| Measured original | 7/8 | 7/8 | 1 |
| Measured original repeat | 7/8 | 7/8 | 1 |
| Measured shadow | 7/8 | 7/8 | 1 |
| Measured active | 7/8 | 7/8 | 1 |

There was exactly one contact-gap episode across these branches: ideal active, seed 21041/case 1, from 580 to 584 ms (4 ms). The counterfactual relaxed gap rule would change that single classification while preserving the accepted-plan, floor and 25 mm maximum-drift criteria. It only re-labels the identical recorded trajectory; it does not improve the physics or prove stable grasping. In the measured study all four policy failures were the same seed/case, 21042/0, with maximum drift 25.61–27.85 mm and no recorded finger gap; the hypothetical 4 ms or 20 ms allowance changes none of them.

## Detail of the 4 ms event

In the separately instrumented ideal case, raw finger contact was absent at post-step samples 580 and 582 ms and returned at 584 ms. Simulated palm normal load at 580/582 ms was 0.391/0.270 N. The object shifted 8.27 mm relative to the palm from 580 to 602 ms. Relative to its position at contact recovery (584 ms), its maximum displacement over the following 200 ms was 11.08 mm, at 710 ms; no floor contact was recorded in that 200 ms window. By comparison, the paired original moved 0.011 mm from 580 to 602 ms and at most 0.071 mm during the 200 ms after 584 ms. These are simulator measurements, and the separate policies diverged dynamically; they do not establish the cause of the gap or guarantee retention beyond the simulation horizon. `contact_gap_detail.png` plots raw contact, displacement, forces and middle joint position. Force data are simulator values and not calibrated hardware measurements.

## Planner timing

For the eight capture runs per mode, both recorded 358 planner calls. In ideal mode, actual recorded elapsed time exceeded 20 ms on 36 calls but the frozen decision clock classified none as late. In measured mode, actual elapsed time exceeded 20 ms on 35 calls and the planner classified 35 as late. The median across captures of each capture's 95th-percentile actual elapsed time was 20.86 ms ideal versus 21.61 ms measured. These are Python wall-clock measurements on this machine, not a hardware real-time guarantee; timing modes use independently captured trajectories. Each capture is counted once, avoiding repeated planner timing values inherited by replay branches.

## Reproduce

`python -B -m experiments.analyze_phase_gaps --inputs results/phase_timing_comparison_20261206/ideal results/phase_timing_comparison_20261206/measured --output-dir <new-directory>` from the repository root. The analysis refuses incomplete/no-floor traces and checks original scores. `python -B -m unittest experiments.test_analyze_phase_gaps` runs three synthetic checks. `plot_gap_event.py` recreates the English event figure from the copied `event/` CSVs. Test data, gap episodes, per-branch scores and timing summaries are included here. No machine learning is used.
