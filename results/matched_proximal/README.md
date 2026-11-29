# Matched first-contact comparison for proximal finger closure

## Goal and replay protocol

The earlier cuboid study changed proximal finger targets but did not control planner and arm deadline decisions; none of its variant/original pairs passed the pre-contact screening. This study records one real-deadline baseline simulation for each launch/profile, including planner results, planner overrun decisions and the full actuator-control vector at each physics step. On the same model and launch, it replays those recorded decisions and actuator commands through the first collision, then allows the normal closed-loop controller to run again. Three independent post-contact replays use proximal target scales 100%, 85%, and 75%.

The baseline and every replay use the same `ProximalCushionClosure` class, including 100% as the control. The scales change the index proximal reference from 0.8 to 0.8/0.68/0.6 rad, and the middle/ring proximal references from 1.2 to 1.2/1.02/0.9 rad. Thumb targets are unchanged. The scales are **reference goals**, not hard constraints on measured joint angle. No arm cushioning variant is evaluated here.

At the first completed contact physics step, before the subsequent close command, each replay compares the complete recorded `qpos`, `qvel`, actuator activation `act`, and `ctrl` arrays against the captured run. Any maximum absolute element difference above 1e-9 causes the experiment to fail. All 39 validated replays had a maximum difference of exactly zero. This check covers the listed arrays, not every MuJoCo solver-internal variable or Python controller state. Replayed arm tracker internals are freshly initialized; the post-contact arm filter resumes feedback with actual measured deadlines, so its later decisions and trajectories may vary between runs. In the saved sample the overall replay deadline-miss count ranged from 0 to 2. The 100% replay, not the captured run, is the comparison baseline. Replays are performed in a fixed 100%, 85%, 75% order, a possible timing confound.

Only a captured run with an accepted plan and a first contact is branched; unaccepted captures remain in `analysis/captures.csv` and the raw trials, not silently counted as successful comparisons. Planner objects and commands are stored in memory while the branches run, not archived; re-running this code records new decisions and need not recreate these exact trajectories. No changes are made to the default controller, no real hardware is tested and no machine learning is used.

## Main validation

Seeds 1401 and 1402, cases 0–3, normal and noisy observations: eight physical throws, 16 launch/profile captures. Thirteen captures accepted a plan and reached contact; three did not accept a plan. Each eligible capture produced three first-contact-matched replays, giving 13 matched comparisons per tested scale. The same physical launches occur under both observation profiles; profile results are not independent physical throws. These are conditional results on captures that could be replayed, not the overall project catch rate.

| Observation | Matched captures | 100% held | 85% held | 75% held | 85% losses vs 100% | 75% losses vs 100% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal | 6 | 6 | 5 | 5 | 1 | 1 |
| Noisy | 7 | 7 | 6 | 4 | 1 | 3 |

No shorter-angle replay rescued a failed 100% replay in this sample. In normal/noisy observations, median change in peak proximal angle was respectively -0.145/-0.110 rad at 85% and -0.266/-0.201 rad at 75%; median peak proximal speed decreased as well. For the 80–200 ms post-contact window, median change in peak relative outward velocity was -0.0022/-0.0003 m/s at 85%, and -0.0108/-0.0161 m/s at 75%. This diagnostic is the peak object velocity relative to the palm opposite the pre-contact incoming direction; it is not a coefficient of restitution. Median changes in the simulated first-100-ms peak normal load were within 0.4 N in magnitude across the four groups; forces are not calibrated physical-hardware measurements. Do not treat a small median change as a reliable general improvement in impact or friction.

On the first recorded contact step of the 13 control replays, the geometry with largest normal load was `hand/mcp_joint_2` in seven, `hand/mcp_joint_3` in one, and `hand/palm_lower` in five. This is consistent with examining near-palm contact, but first-contact dominant load alone does not prove the finger caused a later rebound or failure.

![Matched outcomes and contact metrics](analysis/summary.png)

The paired outcomes and changes are in `analysis/pairs.csv`, all capture eligibility in `analysis/captures.csv`, group summaries in `analysis/summary.csv`, and individual outcomes in `trials.csv`. Failures are retained in paired data rather than excluding them from the performance comparison.

## Supplemental failure probe

After main validation, a separate re-run of seed 1402 case 2 added logging for first floor contact, first loss of finger contact after the initial 300 ms, and drift exceeding 25 mm after that settle period. The re-run captured new planning decisions and is not the identical archived validation trajectory. In the normal-profile re-run, both 85% and 75% branches lost finger contact after the settle period; the 75% branch also later exceeded 25 mm drift. In the noisy re-run, 75% lost finger contact; 85% and 100% met the existing hold criterion. No floor event was logged in these particular replay branches. This is evidence of lost support in those reruns, not proof of a universal failure mechanism. See `failure_probe/trials.csv` for exact times and the independent replay checks.

## Reproduce

From the repository root using the project Python environment:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python -m experiments.matched_proximal --seeds 1401 1402 --cases 0 1 2 3 --profiles normal noisy --output-dir runs/matched_proximal
python -m experiments.analyze_matched_proximal --input runs/matched_proximal/trials.csv --output-dir runs/matched_proximal/analysis
```

The main validation was generated before the supplemental failure-event fields were added; the newer script records them in future runs. Real deadlines make the number of accepted captures variable. The next step is to investigate the lost-support cases with contact sequence, finger loading, and geometry-aware bounded closure; choose a smaller angle only when support is maintained, and compare these controls on fresh matched launches. Arm cushioning needs its own independently matched real-time and stroke study.
