# Did delayed finger references persist when support was lost?

This is a retrospective diagnostic of the four **already recorded** matched captures in `results/phase_loss_audit`; no simulation or controller was changed. It compares the active contact-phase policy with its paired original and records estimated middle/ring phase lag, joint position and actuator-target differences, and support at 100, 180, 220 and 300 ms after first contact. The first-contact states were matched for recorded qpos, qvel, activation and controls, but solver/controller internals and later deadline behavior were not guaranteed identical. These four deliberately selected captures are not a general success-rate sample.

The lag is estimated using the sample immediately before the first increase of the middle phase as phase-clock zero; the recorded step is 2 ms, so the clock alignment is approximate. The 140 ms completion threshold is specific to the archived controller configuration. `reference_phase_complete` means the corresponding phase has reached 140 ms; it is not an actual joint completion or a guarantee of contact. `actuator_target_difference` compares stored MuJoCo actuator controls, not measured torque or contact force. The loaded mask and stable opposition are existing simulator-derived diagnostics; stable opposition is a geometric proxy, not force closure.

| Capture | Active held | Middle/ring phase lag at 100 ms | At 220 ms | At 300 ms |
| --- | --- | --- | --- | --- |
| 1901/3 noisy, 1 | No | 37.45 / 37.35 ms | both reference phases complete; no loaded contacts | no loaded contacts |
| 1901/3 noisy, 2 | Yes | 37.45 / 37.35 ms | both reference phases complete; stable opposition | stable opposition |
| 1902/0 normal, 1 | No | 38.35 / 38.35 ms | both reference phases complete; no loaded contacts | no loaded contacts |
| 1902/0 normal, 2 | No | 38.35 / 38.35 ms | both reference phases complete; no loaded contacts | no loaded contacts |

At 220 and 300 ms the stored middle/ring actuator targets agree with the original at the precision in the CSV for all four captures, even though the internal phase clocks retain roughly 37.5–38.5 ms lag. The reference is clipped at its final shape: a clock lag after completion is **not** a continuing position-reference difference. Actual joint positions differ because of the preceding physical evolution. Likewise, the 1901/3 successful and failed captures have essentially the same lag, so lag alone does not predict dropping. The data are consistent with early changes affecting later contact dynamics, but do not establish the causal mechanism or prove that a catch-up controller would help. Blindly accelerating the phase after 220 ms cannot change a shape reference that has already finished.

The next controlled experiment should examine contact geometry and relative normal motion **before** support is lost, including actual load and first separation; compare an early, bounded intervention against original, shadow and repeat on matched captures and new launches. Forces and contact sensing remain simulated, and the result does not demonstrate hardware safety or friction robustness. No machine learning is used.

## Reproduce

From the repository root:

```powershell
& 'D:\test code\.venv\Scripts\python.exe' -B -m experiments.analyze_phase_lag --input-dirs results/phase_loss_audit/case1901 results/phase_loss_audit/case1902 --output results/phase_lag_audit/phase_lag.csv
& 'D:\test code\.venv\Scripts\python.exe' -B -m unittest experiments.test_analyze_phase_lag
```

The phase-based contact transition idea is related to [adaptive switching control for contact maintenance](https://pmc.ncbi.nlm.nih.gov/articles/PMC8356049/); that work concerns a different robot task and does not establish effectiveness for this catch. [CoorGrasp](https://ada-grasp-ctrl.github.io/) motivates coordinating contact and manipulation, but its larger pipeline contains learned components; none are used here. No external code was copied.
