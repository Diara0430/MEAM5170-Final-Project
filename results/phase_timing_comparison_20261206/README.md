# Contact-aware phase feedback and timing — 2026-12-06

The existing experimental `ContactPhaseClosure` temporarily slows the middle and ring proximal reference when the corresponding simulated finger is loaded but stable opposing support is not detected. Phase lag is bounded; nominal goals remain unchanged. This is an idealized simulator-based contact proxy, not a measured tactile pipeline, hard speed/force limit, or proof of force closure. The controller remains opt-in and was not deployed.

Two serial studies used seeds 21041, 21042, 21044 and 21045, cases 0 and 1, normal observation profile. Each study captured eight accepted/contacted trajectories and ran four branches (original, original repeat, shadow, active): 16 captures and 64 matched replays overall. Captured planner decisions and actuator commands were replayed through first contact. In all branches the recorded first-contact `qpos`, `qvel`, `act` and `ctrl` matched the respective capture exactly (recorded maximum difference 0); solver internals and Python controller state were not exhaustively verified. The two timing modes used newly generated captures and are not pairwise matched across modes.

| Timing | Policy | Held / 8 | Qualified / 8 | Gains / losses vs original |
| --- | --- | ---: | ---: | --- |
| Ideal | Original | 8 | 7 | — |
| Ideal | Original repeat | 8 | 7 | 0 / 0 |
| Ideal | Shadow | 8 | 7 | 0 / 0 |
| Ideal | Active | 7 | 6 | 0 / 1 |
| Measured | Original | 7 | 4 | — |
| Measured | Original repeat | 7 | 5 | 0 / 0 for held |
| Measured | Shadow | 7 | 4 | 0 / 0 |
| Measured | Active | 7 | 5 | 0 / 0 for held |

Ideal timing freezes the controller decision clock, so no solver or command is counted late; nominal one-period planning latency is still modeled. It does not establish real-time capability. The median across the eight original ideal-mode captures of their per-capture 95th-percentile recorded QP elapsed time was 20.86 ms; across those captures 36 recorded QP calls exceeded 20 ms in actual elapsed time even though ideal timing suppressed their deadline effect. These elapsed values include the current Python/computer environment and are not independent hardware benchmarks. Measured mode uses actual wall-clock decisions; the original branches reported 56 missed arm commands in total and repeated originals reported 40. One of eight measured-mode original/repeat pairs disagreed on `qualified` although all agreed on `held`. Counts are conditional on the eight accepted/contacted captures, and the same seed/case fixtures were investigated earlier; these are not representative project-wide probabilities.

## Focused failure

A new ideal-timing capture of seed 21041/case 1 was re-run with detailed observers. Original, repeat and shadow held, while active did not; recorded first-contact states matched. In the active branch the raw finger-contact signal was absent in two consecutive 2 ms samples, at 580 and 582 ms after first contact, and contact later returned. No floor contact was reported, and final recorded maximum drift was 20.15 mm, below the 25 mm drift threshold; the continuous-contact rule is what made this run not held. During 300–800 ms, the simulator's geometric stable-opposition proxy was active in 211/251 frames for active versus 251/251 for original. Proxy opposition is not a force-closure guarantee.

The active branch's 80–200 ms outward relative-speed proxy was 0.967 m/s versus 0.361 m/s for original in that capture; this is one simulation observation, not a measured coefficient of restitution. Peak measured middle proximal speed during the first 300 ms was 10.17 versus 9.84 rad/s. Both recorded middle and ring proximal actuator torque reached the 0.95 N m model limit; slowing a reference did not guarantee lower actual peak torque. Simulated contact forces and tangential velocities are model diagnostics, not calibrated hardware measurements. The detailed figure and raw CSV files are under `case_diagnostic/capture_1/`.

These observations do not establish a universal causal mechanism or demonstrate that active phase feedback improves catching. Earlier phase experiments also reported regressions, so leaving the default unchanged is appropriate. Next work should investigate timing-sensitive plans and mechanically informed support maintenance with matched captures and measured-timing validation, without treating brief geometric opposition as guaranteed retention.

## Reproduction

From the repository root, run `python -B -m experiments.matched_contact_phase --seeds 21041 21042 21044 21045 --cases 0 1 --profiles normal --output-dir <new-directory>` with `MEAM_TIMING=fixed` for ideal or `MEAM_TIMING=measured` for actual timing. Then run `experiments.analyze_contact_phase` on the saved trials CSV. For the detailed case, run `experiments.phase_loss_audit --seed 21041 --case 1 --profile normal --captures 1` under fixed timing. Use single-thread BLAS and serial simulation; measured outcomes may vary. Both `experiments.test_contact_phase` and `experiments.test_timing` passed (8 tests). No machine learning was used.
