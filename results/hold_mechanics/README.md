# Contact mechanics during the hold window

## Purpose and method

This observer-only experiment records the previously computed `ContactMotionAudit` data throughout the selected 2.3 s post-contact window: per-digit normal load, contact-point tangential relative speed and a tangential-force/friction proxy. `collision_gap_audit` now saves these per-step rows for every policy, including original repeat, and accepts `--shape box|ball`. Existing default remains box. Four new deterministic releases (2101 cases 0/3 normal; 2102 cases 1/4 noisy) are simulated with each shape. Each capture has original, shadow, experimental phase-delay and original-repeat branches. First-contact qpos, qvel, activation and control match within 1e-9 within each shape/capture, not across shapes; simulator solver and controller internal state is not fully matched. Reruns and the heavier instrumentation can affect deadline-driven trajectories.

Box has half sizes 32/21/17 mm; ball has radius 25 mm; each has mass 60 g and the same specified friction parameters. The sphere run is explicitly exploratory: this pipeline is inherited from the box experiment and includes a synthetic noisy rotation observation of the simulated object. The orientation of an unmarked physical sphere is generally unobservable to that camera model; its ball results are not a validated real-sensor pipeline. The underlying shape-catch helper still has cuboid-specific naming and metadata, so this audit records the actual CLI-selected geometry in its own trial CSV. Results are not an apples-to-apples shape benchmark or evidence of real-world robustness.

Contact dynamics are sampled every 2 ms, using completed-step contact force and pre-step generalized velocity, with time stamps at step start. Post-step digit/motion rows are 2 ms later. A loaded point has normal force >=0.02 N; group speed is the normal-force-weighted instantaneous tangential relative velocity at detected solver points, and group friction ratio is the maximum `||Ft||/(mu*Fn)` among points with `Fn >= 0.1 N`. The latter uses the solver's translational friction coefficient as a diagnostic proxy, not a guaranteed full friction-cone margin. The per-window P95 of this per-step maximum is not a probability, and missing values mean no eligible contact rather than zero. Contact identities can migrate and these are not tracked material-point trajectories; the metrics, object-relative motion and rotation cannot independently distinguish rolling, sliding and contact migration. No learned method or control change is introduced.

## Results

| Shape / observation | Throws | Original held | Experimental held | Original-repeat held |
| --- | ---: | ---: | ---: | ---: |
| Box / normal | 2 | 2 | 1 | 2 |
| Box / noisy | 2 | 0 | 0 | 0 |
| Ball / normal | 2 | 2 | 2 | 2 |
| Ball / noisy | 2 | 2 | 2 | 2 |

These are deliberately small exploratory cases, not statistically supported success rates. Original and shadow outcomes matched in each capture. No cross-shape efficacy inference is justified, and changing the contact-delay controller's default is not justified.

In the 2101/case 0 box capture, the original held and the active branch did not. Neither branch reached the floor or exceeded the 25 mm hold-displacement threshold. The active branch had exactly one post-step sample without raw finger contact at the scoring window start, 300 ms; contact was present at the next 2 ms sample and thereafter. This one-step gap within the scoring window fails the current **strict** continuous-contact criterion; the full absence began at 256 ms and lasted 46 ms as documented in `results/gap_score_sensitivity`; it does not prove a physical drop. Original had no missing finger-contact steps in that window. Maximum hold displacement was 5.084 mm original versus 2.461 mm active, and maximum relative rotation from the 300 ms reference was 4.08° versus 5.40°. The score does not penalize that rotation. This observation suggests an eventual evaluation study of contact-persistence thresholds, but no threshold was changed and any tolerance would need to be justified against actual object motion and real sensing.

From 300–800 ms in that box case, original middle had loaded contact on 250/250 steps; active middle on 221/250, while the palm was loaded on 250/250 steps in both. The force-weighted middle tangential-speed medians were 3.40 mm/s original and 2.81 mm/s active; the middle friction ratio P95 was near 1 in both. These are simulated solver diagnostics and **do not prove** sustained material slip, friction insufficiency or which controller is safer. In the 2101/case 0 ball original run, the physical simulated sphere rotated about 31.38° relative to its reference while held passed; the ball's rotational symmetry and synthetic orientation observer limit physical interpretation, and the held criterion currently tests translation and contact rather than rotation.

![Matched cuboid hold trajectory](analysis/box_case0_hold.png)

`analysis/trials_summary.csv` retains held/qualified outcomes, displacement, maximum relative rotation and first-contact match; `analysis/windows.csv` has all groups and per-window observed sample counts, loads, tangential-speed statistics and friction-proxy coverage. Each case contains full per-policy `*_contact_dynamics.csv`, `*_motion.csv`, `*_digits.csv`, and gap observations where applicable. For floor-terminated trials, windows after termination contain zero samples, not zero load.

Next, define an explicit event-based comparison of strict contact and brief gaps while keeping the original score intact, and pair it with physically meaningful object pose, contact persistence and margin metrics. Separately, evaluate whether the tactile assumptions of a per-finger control method such as [calibration-free force-feedback slip control](https://pmc.ncbi.nlm.nih.gov/articles/PMC12926654/) can be simulated without future-state knowledge; its real experiment and sensor arrangement differ from this catch task. Track material contacts or use a validated slip estimator before labeling relative motion as actual slip. Test more independent throws, varied box dimensions and shapes, noise and observation occlusion before controller deployment.

## Reproduce

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MPLBACKEND='Agg'
python -B -m experiments.collision_gap_audit --seed 2101 --cases 0 3 --profile normal --duration-s 2.3 --shape box --output-dir runs/mech_box
python -B -m experiments.collision_gap_audit --seed 2101 --cases 0 3 --profile normal --duration-s 2.3 --shape ball --output-dir runs/mech_ball
python -B -m experiments.analyze_hold_mechanics --inputs runs/mech_box runs/mech_ball --output-dir runs/mech_analysis
python -B -m experiments.plot_hold_mechanics --case-dir runs/mech_box/case_0 --output runs/mech_analysis/box_hold.png
python -B -m unittest experiments.test_hold_mechanics
```

