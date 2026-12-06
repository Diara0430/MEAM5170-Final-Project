# Real-Time Robotic Catching

**MEAM 5170 · Group 24 · Tianyue Jia, Qianya Gao, and Xinyi Li**

The team studied how to reach a moving object, leave enough joint travel to brake, and close the fingers in time to retain it. The course poster links the two-stage acceleration MPC and nominal torque tracker to paired comparisons of contact preview, velocity feedforward and finger closure. [Open the 40 × 30 inch poster](group_24_poster_f26.pdf) · [Control comparisons and trial data](evidence/control_poster_sources.md).

The contact frames and force curve show the same steady-wind catch (seed 4001, case 3). At first touch, 1.140 s after launch, the hand exerted 33.59 N on the ball. The force fell to 4.12 N after 20 ms and 0.51 N after 230 ms. Each value is the magnitude of the vector sum of the hand-on-ball contact forces exported from MuJoCo at 2 ms intervals. The blue arrow shows that force direction projected into the camera view. The ball approached the main load-bearing finger at 14.6° to the local inward normal. [Force samples](evidence/contact_force_4001_3.csv) · [Per-contact forces and positions](evidence/contact_points_4001_3.csv) · [Angle, coordinate definitions and archive checks](evidence/contact_force_4001_3.json).

For the oral presentation, the [vector force curve](figures/contact-force.svg) and [paired simulation frames](figures/contact-force-frames.jpg) show the same catch. The [archived trial outcomes](../results/perception_audit/trials_predictive_contact.csv) and [original simulation entry point](../experiments/render_final.py) identify the replay.

![Approach and hold for a descending ball at left and a rising ball at right. Cyan dots are delivered camera observations and magenta marks the MPC target.](figures/two-mobile-intercepts.jpg)

## The results behind the poster

| Question | What the simulations showed | Figure or experiment |
|---|---|---|
| During braking, how much does an estimated contact model help? | On 128 matched box throws, the two controllers shared a braking reference. Including the object in the pre-confirmation torque filter reduced first-touch joint 6 violations from 111 to 32. Holds changed from 93 to 92 and seven-joint-qualified catches from 4 to 63. | [One row per paired throw](evidence/brake_preview_pairs.csv) |
| Does the hand need both a speed-dependent finger angle and a backup closure trigger? | On the same 96 front throws, ordinary closure qualified 27 catches, speed-gated preshape alone 36, the touch-and-observation fallback alone 33, and both 43. Together the rules gained 17 and lost one relative to the baseline. | [Per-throw and per-policy scores](evidence/hand_closure_pairs.csv) |
| Does predicting contact make the catch easier on the arm? | On 96 new paired throws, both controllers held 70 objects for two seconds. Waiting for the delayed touch signal yielded 0 seven-joint-qualified holds. Predicting contact yielded 37, including 2 of 24 gust trials. The two independent cohorts gave 0→11/32 and 0→26/64. | [Editable figure](figures/contact-prediction.svg) · [Team contact controller](../results/perception_audit/README.md) |
| At the same planned intercept, how does palm speed affect impact? | Of 40 held-out throws, 30 made contact at all three tested speed levels. Moving the palm faster along the incoming ball’s path lowered peak hand-on-ball force in the first 20 ms for 24 of those 30. The median paired changes from low to high were +0.282 m/s and −1.65 N. Across all 40 throws, the high-speed constraint yielded 16 qualified holds. A soft speed target at the same point and time yielded 21. | [Fixed-intercept speed experiment](../results/fixed_speed/README.md) · [Paired trial data](../results/fixed_speed/validation.csv) |
| Where should the hand be soft? | On the team's 384 matched throws, soft fingertips alone gave 63 stable holds and 3 qualified. A full glove with a 20 ms contact time constant gave 290 stable holds and 246 qualified. This is simulated contact compliance, which needs hardware calibration. | [Team hand-padding comparison](../results/finger_model/README.md) · [Closure timing](../results/cushion/README.md) |
| Which change helped the mobile arm? | With 234 scheduled slots per controller, bias-compensated PD qualified 48, inverse dynamics with planned-velocity feedforward qualified 105, and the same tracker with 25% lower finger stiffness qualified 118. On the 107 balls physically launched by every controller the counts were 47, 64 and 67. The extra stiffness gain has a paired 95% interval of −6.8 to +18.4 percentage points. | [Editable figure](figures/mobile-tracking.svg) · [Paired evidence](evidence/README.md) |
| What limits two-cart throughput? | Across 156 throws in eight sequences, light camera noise gave 77 assignments and 28 qualified catches (11.0/min). With 4 mm noise and 10% dropped frames, there were 83 assignments and 20 qualified catches (7.9/min). | [Two-cart data](evidence/dual_cart_slots.csv) · [Assignment demo](media/two-cart-burst-assignment.mp4) |

Wind estimation, fallback interception, rotating geometry, and the scanned-object tests have their own [wind ablation](../results/wind_rolling/README.md), [rotating-object study](../results/irregular_catch/README.md) and [held-out shape results](../results/scanned/README.md).

## Clips for the talk

- [One cart, continuous mixed flight](media/single-cart-mixed-flight.mp4). At **00:12.50** ball 6 launches. Four delivered camera frames give the first fit at 12.58 s, the base responds at 12.60 s, and the first arm plan takes effect at 12.62 s. Contact comes at 13.32 s after 0.313 m of base travel. At **00:17.50** ball 8 starts rising and reaches the hand nearly level. It stays held but peaks at 6.27 rad/s². This illustrated sequence had 13 launches, 6 stable holds and 4 qualified catches.
- [Two carts, continuous burst assignment](media/two-cart-burst-assignment.mp4). At **00:02.92** each cart receives a different observed track. At 03.20 s both carts are occupied. At **00:10.66** the remaining travel time rules out another interception. This illustrated sequence had 18 throws, 11 assignments and 4 qualified catches.
- [Two mobile interceptions, slide image](figures/two-mobile-intercepts.jpg). The left pair shows a descending ball at −76°; the right pair shows a different ball rising at +8° just before contact. Cyan marks delivered observations and magenta marks the applied MPC target. Both illustrated catches qualified.

The clips are individual recorded sequences. The paired tables above use separate cohorts. The fixed-arm contact test assumes computation meets its deadlines and scores a two-second hold. The local single-cart tests enforce measured 20 ms planning and 2 ms motor deadlines and require at least 450 ms of continuous finger contact. If a ball stays in the hand at the next launch, the sequence stops and its remaining scheduled slots still count.

## Reproduce a result

Run from the repository root. The evidence check needs only Python's standard library.

```sh
python presentation/evidence/verify.py
python -m pip install -r presentation/code/requirements.txt
python presentation/code/run.py doctor
python presentation/code/run.py mobile --seed 18891 --shots 1
```

Use the [simulation entry points](code/README.md) for fixed-arm, single-cart, dual-cart and three-way paired runs. To replay the fixed-arm contact benchmark with the team's existing controller, run these cohorts separately. Each JSON checkpoint can resume with the same arguments.

```sh
python -m presentation.studies.contact_holdout --cohort holdout --output presentation/local-runs/contact-32.json
python -m presentation.studies.contact_holdout --cohort confirmation --output presentation/local-runs/contact-64.json
```

Both contact policies receive a 20 ms delayed contact signal and have no fingertip-force input. After detection, the waiting arm filter uses the simulated object state. The predictive arm filter propagates a model of the object and brakes on predicted touch. See the [main controller handoff](../HANDOFF.md) for the group's standard entry point.

**Reproducibility check with the public Python packages.** Both cohorts were run again from this checkout on the same 96 launch fixtures. All 192 seven-joint-qualified outcomes matched the archive, giving 0 versus 37. One stable-hold label changed for the waiting controller (cylinder, seed 24102, case 1). Its catch still exceeded a joint limit. The public-package replay therefore held 71 versus 70, compared with 70 versus 70 in the original archive.
