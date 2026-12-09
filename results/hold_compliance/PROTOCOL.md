# Hold-compliance development and confirmation protocol

The cohort and variants were registered before the development sweep; the conservative candidate
was fixed after the initial smoke check and before reviewing aggregate sweep results. The controller is classical model-based control,
not a fitted policy. It reads only robot joint state and the delayed binary contact signal;
simulated forces and object poses in the diagnostics are evaluator-only.

`HoldComplianceClosure` starts a smooth 80 ms transition either 150 or 300 ms after the delayed
contact signal. At the final setting it scales the proportional position error by 0.50 or 0.75
and aims for damping proportional to the square root of that scale. It maps the resulting torque
into the original position-actuator command; clipping that command between the current joint
position and the unmodified target avoids issuing a new target across the current position.
Clipping and actuator limits can change the intended damping. This is a position-servo compliance
proxy, not measured grip-force regulation, and it cannot guarantee that contact load falls or that
the physical finger never moves outward under an external load. It does not mutate the shared
MuJoCo model. Onset occurs after the contact signal is available, not at hidden true contact time.

Two additional fixed-form reference options were added after the gain-sweep development summary
and a two-object smoke check, so their development results are exploratory, not preregistered
confirmation evidence. `hold_cap` caps
joint torque using known object mass, an assumed friction coefficient 0.8, safety factor 2,
acceleration allowance 1 m/s² and fingertip Jacobian column norms. The assumed fingertip force
bound and moment arms do not prove force closure or prevent physical opening. The separate
`hold_tactile_reference` explicitly requires upper-bound simulation access to contact forces,
contact positions and normals, and adds bounded feedback toward friction ratio 0.7; it is compared
with `tactile_reference_base` under the same true-state, zero-delay assumptions. The tactile
reference is not the blind realizable controller, and a friction-ratio threshold is not guaranteed.

Development: existing seeds 1301–1306; `DEV` 8 scanned objects and the four original shapes;
8 seeded throws per object; original realizable policy and the four fixed, predeclared gain/delay
combinations. Configurations are paired on seed, case, geometry and camera noise. An independent
seed group runs in one single-threaded process; individual completed rows are checkpointed.
The four configurations are hand-designed engineering choices; no policy is fitted to outcomes.

The development processes were started with per-finger diagnostics enabled. While they were
running, the source was changed so these added columns are off by default and explicitly
enabled by the study runner. A repeat of seed 1301/case 0 confirmed that explicit activation
reproduced every CSV value from the original instrumented process; two default-off archive
fixture comparisons are in `default_off_archive_checks.csv`.

Confirmation seeds: **753001–753006**, chosen before inspecting the development sweep and searched
against result CSV/JSON/Markdown files (no isolated matching numeric tokens). Confirmation consists
of the eight held-out `TEST` scanned objects, four original shapes, and ball calm/steady/gust; these
seeds were not used in `results/`. The candidate **0.75 gain / 300 ms delay is fixed in advance**
as the most conservative of the four changes. It is compared with the realizable baseline without
choosing parameters by optimizing trial outcomes. The remaining variants are diagnostic only.
The development screen checks whether this candidate has at least as many held and qualified
outcomes as baseline on the eight DEV objects; the test is reported even if it fails. No parameter
is retuned after confirmation.

Official scoring remains unchanged. Report held, qualified, floor contact, median hold normal loads,
per-group contact friction ratios and palm-frame center-relative speed. The latter is not the same
quantity as local contact-point slip. Exact McNemar tests use matched throws; the object and seed
grouping also needs to be described when interpreting statistical evidence. An option is adopted
only if the confirmation held count is not significantly lower and held or qualified improves.

## References

- [Prattichizzo and Pozzi, *Robot Grasp Control*](https://sirslab.dii.unisi.it/papers/2020/Prattichizzo-Pozzi2020_RobotGraspControl.pdf): grasp-force distribution and friction-cone constraints.
- [Pfanne et al., *Object-Level Impedance Control for Dexterous In-Hand Manipulation*](https://portal.fis.tum.de/en/publications/object-level-impedance-control-for-dexterous-in-hand-manipulation/): model-based impedance and internal-force allocation under friction constraints; its contact-force formulation assumes information this blind controller does not have.
- [Griffin et al., force feedback and grip-force control](https://www.mech.utah.edu/wp-content/uploads/2012/01/Griffin05_Presense_Preprint.pdf): motivation for an explicit margin and distinction between measured-force feedback and an open-loop gain reduction.

These references motivate the experiment. They do not establish that this particular gain-reduction
proxy provides adequate friction margin; that must be measured or demonstrated experimentally.

## Correction to the exploratory tactile reference

The first reference run incorrectly clipped all actuator torques against `actuator_forcerange`,
including actuators for which `actuator_forcelimited` is false. Those inactive ranges were
zero-valued, so this implementation inadvertently zeroed commands; its tactile-controller
outcomes are invalid and must not be used to evaluate the controller. The original raw files are
retained for audit. Before inspecting any corrected outcomes, the fix was restricted to applying
the range only where MuJoCo marks it active; separate regression tests check both active and
inactive ranges. The identical development throws are rerun as `tactile_fixed` and compared
against the already-recorded upper-bound baseline. This is a correction of implementation, not
a parameter selection or a fresh confirmation; other exploratory data remain unchanged.
