# Full hold-window collision and scoring audit

## What changed

`experiments.collision_gap_audit` now accepts `--duration-s` (default 0.8 s, maximum 2.3 s after first contact). `phase_loss_audit.run_branch` now passes that observation horizon through to the step and state observers; the previous default remains 0.8 s. The controller, capture, held criterion and physics are not changed. New `*_motion.csv` files contain post-step object translation in the palm frame, running hold drift, middle/ring joint state, commanded targets and object rotation relative to its pose at the beginning of the hold window. No machine learning is used.

The actual scoring checks the whole run for floor contact and, beginning 0.3 s after first contact, requires continuous raw finger contact and maximum object-center displacement relative to the 0.3 s palm-frame reference of at most 25 mm; the simulation ends at first contact + 2.3 s or on floor contact. Acceptance is also required. This is a project-defined proxy for a held catch: it does not guarantee force closure, immobility, no relative rotation, or real-world retention. The recorded `drift_mm` is a running maximum, not instantaneous sliding distance. Object-to-palm displacement can involve rolling or other relative movement and is not, by itself, proof of surface slip. The new rotation measurement is diagnostic and is not included in the held criterion.

The collision-gap method, threshold, cutoff and limits are those described in `results/collision_gap_audit`. Gap/force samples use the completed-step contacts and pre-step timing at 10 ms intervals; digit and motion rows use post-step timestamps at 2 ms intervals. The two types are offset by 2 ms. Signed geom distances come from simulator collision meshes, not physical sensors; nearest-geometric contact and force-bearing contact are different concepts. A 100 mm distance is right-censored. Raw finger contact for the held criterion is not the same as the 0.02 N loaded mask. Simulation truth, ideal contact sensing and deadlines remain limitations.

## Earlier 2002/5 capture: correction of the failure description

The previous `collision_gap_audit/seed2002/case_5` already saved digit and running-drift traces through 2300 ms even though its collision-gap observer stopped at 800 ms. Reanalysis shows:

| Policy | Held | First drift over 25 mm | Maximum hold-window drift | Floor / finger contact gap |
| --- | ---: | ---: | ---: | --- |
| Original | No | 2070 ms | 25.333 mm | Neither recorded |
| Shadow | No | 2070 ms | 25.333 mm | Neither recorded |
| Original repeat | No | 2070 ms | 25.333 mm | Neither recorded |
| Experimental phase delay | Yes | None observed | 22.919 mm | Neither recorded |

Times in this table are post-step milliseconds after first contact. The original branch failed the project's drift threshold by 0.333 mm; the archived trace shows neither floor contact nor a break in raw finger contact during scoring. Thus describing this case as the object **falling** would be inaccurate: it was a held-criterion failure caused by the displacement threshold. The max-displacement difference between active and original is 2.414 mm in this one paired capture. The old capture lacks later collision-gap and relative-rotation data, so it cannot establish a slip mechanism. Original/shadow/repeat agree in the archived trace.

## New complete-window replays

Four new re-captures of seed 2002/case 5 normal all produced original and experimental held; their four original digit CSVs have identical SHA-256 hashes, so these are repeated recordings, not independent launches. Each original maximum hold drift was 1.311 mm. They are not a replay of the exact earlier captured state and cannot fill in its missing late gap data. New seed 2003 noisy cases 1, 4 and 7 produced held original/shadow/repeat in all three; the active policy failed case 1 after floor contact at 584 ms post-step but held cases 4 and 7. The active case-1 simulation ends on ground contact, so its 2.3 s trace is necessarily incomplete; the other new branches reached the full scoring endpoint. First-contact qpos, qvel, actuator activation and controls matched within 1e-9 in all eligible policy branches; this does not match all solver/controller internal state or eliminate wall-clock confounding. These few targeted cases do not establish general comparative effectiveness.

`hold_summary.csv` records each original, shadow, active and repeat branch, first floor/gap/threshold times and whether the full scoring window was recorded. Full new per-step digit/motion data and 10 ms geometry logs remain in each run folder. The archived copy is included unchanged for independent reproduction. Use fresh, varied throws and object shapes next; if post-contact displacement is the priority, record material-point/contact motion and relative rotation with uncertainty before designing a bounded feedback controller. A targeted physics-based alternative to consider later is the [per-finger force-feedback approach](https://pmc.ncbi.nlm.nih.gov/articles/PMC12926654/), which uses tactile feedback in a different setting; this project does not implement or claim its results.

## Reproduce

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MPLBACKEND='Agg'
python -B -m experiments.collision_gap_audit --seed 2002 --cases 5 --profile normal --duration-s 2.3 --output-dir runs/long2002
python -B -m experiments.collision_gap_audit --seed 2003 --cases 1 4 7 --profile noisy --duration-s 2.3 --output-dir runs/long2003
python -B -m experiments.analyze_long_hold --inputs results/long_hold_audit/old_2002 runs/long2002 runs/long2003 --output runs/long_hold_summary.csv
python -B -m unittest experiments.test_collision_gap experiments.test_long_hold
```

Reruns can yield different captured states and outcomes due to real planner/control deadlines. The no-geometry original-repeat branch is retained to check whether the observer changed the recorded behavior; matching outcomes or digit logs does not prove identical hidden internal state.
