# Proximal finger closure and contact cushioning: exploratory cuboid trials

## Motivation and methods

The observed long cuboid can be pushed away during finger closure. A possible cause is excessive motion of a finger segment near the palm, but the video observation alone does not establish which contact or joint causes the failure. In this LEAP model, joints 1, 5 and 9 are the proximal flexion joints for the three non-thumb digits; the thumb has a different kinematic chain. The existing `SphereCageClosure` already uses a separate index-finger trajectory and a thumb preshape. The experimental `ProximalCushionClosure` reduces index proximal target 0.8 to 0.6 rad and middle/ring proximal targets 1.2 to 0.9 rad (25%) while keeping the original thumb goals. These are reference goals, not hard limits on actual joint motion; actual joints can overshoot due to dynamics. This hand controller is opt-in, not the default.

The experiment compares four conditions on the same initial launch and observation profile:

* `original`: existing hand closure and arm braking.
* `shorter`: reduced proximal closure references, original arm braking.
* `cushion`: existing hand closure and the existing `ContactAdmittance` arm reference.
* `combined`: both reduced proximal references and `ContactAdmittance`.

After first contact, the arm admittance uses the **previous-step true simulated object velocity** to set the incoming direction and uses the completed-step simulated hand contact force. It yields in that direction while damping motion and attempting to maintain the palm orientation; it does not optimize a new wrist angle. Its virtual mass is 0.5 kg, damping 12 N s/m and reference stroke 25 mm. The reference stroke is not an actual motion limit: the physical arm can travel farther under inertia and tracking errors. The reference includes a seven-joint constrained QP, but real state can still violate constraints. It is an ideal simulator-input experiment, not a sensor-ready controller or a real-time guarantee. The code does not add machine learning.

Each `rebound_80_200_m_s` is the maximum nonnegative component, between 80 and 200 ms after first contact, of object velocity relative to palm velocity **opposite the pre-contact incoming direction**. This is a diagnostic velocity, not a coefficient of restitution or proof of why a failure occurred. `palm_retreat_200_mm` is the maximum palm displacement in the incoming direction within 200 ms, relative to the first logged post-contact frame. `peak_normal_first100ms_N` is the simulated summed hand contact normal-load peak; it is not a calibrated real-hardware force. Qualification retains the existing criteria for arm speed, acceleration, position margin and actuator force as well as the two-second holding test.

## Results and limitations

Pilot seed 1381 case 0 was used for initial checks. The exploratory set used seeds 1391 and 1392, three cases each, both observation profiles, and all four variants: 48 full runs. All six initial throws appear in each condition and profile. All outcomes remain in `trials.csv`, including unaccepted plans and failed catches.

| Profile | Variant | Accepted arm plans | Held | Held and qualified | Total runs |
| --- | --- | ---: | ---: | ---: | ---: |
| Normal | original | 0 | 0 | 0 | 6 |
| Normal | shorter | 0 | 0 | 0 | 6 |
| Normal | cushion | 0 | 0 | 0 | 6 |
| Normal | combined | 2 | 0 | 0 | 6 |
| Noisy | original | 1 | 1 | 0 | 6 |
| Noisy | shorter | 1 | 1 | 1 | 6 |
| Noisy | cushion | 0 | 0 | 0 | 6 |
| Noisy | combined | 0 | 0 | 0 | 6 |

Although launch conditions match, real deadline decisions are not replayed. Applying different numbers of pre-contact plans can change the state at first contact. The analysis screens pairs for both runs accepting a plan, identical first-contact time and applied-plan count, and first normal relative speed within 0.01 m/s; **0 of 36 variant-versus-original pairs passed this screen**. Even passing it would not prove identical full state. The single noisy case accepted by both original and shorter had 5 versus 10 applied plans, so its outcomes cannot establish an effect of proximal angle. Do not interpret these counts as a controlled success-rate or force improvement. In particular, an unaccepted plan means the hand may not close, so its failure cannot be attributed to the tested finger action.

The two cushioning conditions recorded 17,461 post-contact buffer updates; 16,062 took more than the 2 ms physics timestep on this run. The simulation does not withhold a late admittance reference, so its apparent physical response is optimistic for real-time use. There were 67 buffer QP failures, all in one profile/variant aggregate. In one accepted combined run, measured palm travel within 200 ms reached 48.6 mm, exceeding the 25 mm *reference* stroke. Together with the variable planning, this prevents recommending the present buffer as an improved default.

![Exploratory outcomes](analysis/summary.png)

`analysis/summary.csv` includes accepted counts and accepted-only median forces and velocities; `analysis/pairs.csv` retains the pre-contact screen and differences for all 36 pairs. Simulated force peaks, actual peak proximal angle/speed, arm joint limits, solver deadline counts and outcomes are in `trials.csv`. This is a small diagnostic study and large simulated forces are not validated hardware measurements.

## Open references

* [Minimalist Compliance Control](https://github.com/real-stanford/minimalist_compliance_control) contains a non-learning wrench-estimation/compliance path with LEAP and MuJoCo support, and also contains optional learning components. Its model-based and compliance code are useful references; its documented update rate and robot assumptions differ from this impact problem. No code is copied here.
* [LEAP Hand Controller](https://github.com/Msornerrrr/leap_hand_controller) integrates per-fingertip Cartesian admittance, force estimation and inverse kinematics for LEAP. It targets a different ROS/hardware stack and is a conceptual reference, not a validated drop-in catching controller.
* [Impact-Aware Bimanual Catching of Large-Momentum Objects](https://arxiv.org/abs/2403.17249) examines object motion, contact locations, motion/stiffness/force optimization and compliant tracking. Its bimanual setting differs from this single-hand simulation.

## View and reproduce

From the repository root using the existing project Python:

```powershell
python -m experiments.view_proximal_cushion --seed 1391 --case 1 --profile noisy --variant shorter --speed 0.25
python -m experiments.view_proximal_cushion --seed 1391 --case 1 --profile noisy --variant original --speed 0.25
```

The viewer re-simulates, then plays frames from memory and saves no video; deadline-sensitive trajectories can differ from the archived CSV. Use `--variant cushion` or `--variant combined` to view the buffering experiments, but do not interpret them as proven improvements. To regenerate the results:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python -m experiments.proximal_cushion_study --seeds 1391 1392 --cases 3 --output-dir runs/proximal_cushion
python -m experiments.analyze_proximal_cushion --input runs/proximal_cushion/trials.csv --output-dir runs/proximal_cushion/analysis
```

The next necessary step is to hold or replay the complete pre-contact planner and arm-control decisions on an applied interception, verify matched pre-contact states, then compare contact sequence, rebound, finger speed, retention and joint limits. Independently reduce or decimate the admittance computation, enforce deadline handling and measure actual retreat. Only after these checks can an active controller be selected.
