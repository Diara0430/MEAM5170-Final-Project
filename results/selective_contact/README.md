# Matched digit-contact diagnosis and selective proximal closure

## Question and contact logging

The previous matched comparison found that uniformly shrinking proximal closure could lose retention. This study first records **which digit loses support**, then tests whether shortening only the index proximal goal preserves the middle and ring fingers' nominal reach. It is an exploratory simulation; neither the original controller nor the default capture method is replaced.

At every 2 ms physics step after first contact, the diagnostic sums MuJoCo normal contact forces into index, middle, ring, thumb and palm groups. It records whether a group has at least 0.02 N summed load. Opposing contact requires two different groups, contact positions on opposite sides of the simulated object center, and inward normals with dot product below -0.5; `stable_opposed` requires this condition for 6 ms. The object-center information is used **only by the offline diagnostic**, not by a new control policy. It remains a simulated geometric criterion, not proof of force closure, stability or a hardware tactile measurement. The parent nominal controller still uses simulator-derived contact information elsewhere.

For contacts with normal force at least 0.1 N, `*_friction_ratio` is the maximum magnitude of the two tangential components divided by `(the contact friction coefficient × normal force)` among that group's contacts. It is a model-dependent indicator, **not a direct measurement of sliding or a guarantee of a friction cone**. Forces are simulator outputs, not calibrated hardware loads. Full contact and friction diagnostics run every step; saved `frames.csv` keeps 10 ms samples plus every change of loaded groups, stable opposition, raw finger contact or floor contact. Group force statistics in pair tables use only shared 10 ms timestamps from 300–800 ms after first contact. A pair with shorter coverage is labeled and excluded from complete-window aggregate fractions.

## First study: where support is lost

Seeds 1411 and 1412, cases 0–2, normal and noisy observations: six physical launches and 12 launch/profile captures. Each accepted capture was followed by original 100% and uniform 75% proximal-target replays. All 12 captures were accepted and both replays matched captured first-contact `qpos`, `qvel`, `act` and `ctrl` to within 1e-9; the maximum observed difference was zero. These arrays are not every solver-internal state. After first contact, normal closed-loop control and actual deadline decisions resume. The controller's recorded decisions are not archived and a rerun may produce different results.

| Profile | Pairs | Both held | Original held, 75% failed | Complete 300–800 ms paired traces |
| --- | ---: | ---: | ---: | ---: |
| Normal | 6 | 4 | 2 | 6 |
| Noisy | 6 | 4 | 0 | 4 |

In both normal-profile lost-hold cases, original control had middle and ring loads at all 51 shared 10 ms samples during 300–800 ms, and stable opposed contact at all 51 samples. With uniform 75% targets, the corresponding loaded fractions were 9/51 and 8/51 for the first case, and 0/51 for both fingers in the second. Stable opposition was present at 11/51 and 0/51 samples. Palm load remained detected throughout this common window. These are **two cases**, not a universal cause or evidence that every contact is beneficial. The reduced targets may change object motion and contact geometry, so the load difference does not by itself prove a single joint is responsible.

![Example of matched per-digit normal loads](diagnosis/analysis/contact_example.png)

The plot shows the first of these cases, seed 1411 case 2 with normal observations. The dashed line marks 300 ms, when the existing two-second continuous-finger-contact holding check begins. The vertical scale is symmetric logarithmic to show both small and larger simulated forces. `diagnosis/analysis/pairs.csv` includes coverage and per-group matched fractions for all cases. `diagnosis/frames.csv` includes forces, friction indicators and contact states; thresholds and subsampling must be considered when analyzing transients.

## Second study: shorten index only

Based on the exploratory diagnosis above, an independent set uses seeds 1421 and 1422, cases 0–2, both profiles: six new physical launches and 12 launch/profile captures. All captures accepted a plan. Each capture was replayed with (1) original proximal targets, (2) all three non-thumb proximal goals at 75%, and (3) only the index proximal goal at 75%, with middle, ring and thumb references retained. All 36 replayed first-contact `qpos`, `qvel`, `act` and `ctrl` comparisons were exactly zero. The 75% index target changes from 0.8 to 0.6 rad; uniform shortening also changes middle/ring from 1.2 to 0.9 rad. Actual joint angles can overshoot these reference goals.

| Profile | Matched captures | Original held / qualified | All shortened held / qualified | Index shortened held / qualified |
| --- | ---: | ---: | ---: | ---: |
| Normal | 6 | 6 / 3 | 4 / 2 | 6 / 3 |
| Noisy | 6 | 6 / 3 | 3 / 2 | 6 / 3 |

This small sample supports further investigation of preserving middle/ring reach, but does not establish a general improvement in catching or safety. The same physical throws are reused across profiles, and all results are conditional on accepted captures. Index-only shortening had essentially zero median change in the peak outward-relative velocity from 80–200 ms (-0.00017 m/s normal, -0.00016 m/s noisy) and near-zero median changes in first-100-ms simulated peak normal load. Thus this change **did not demonstrate meaningful rebound reduction**. Uniform shortening reduced median outward velocity by roughly 0.012–0.013 m/s while losing more holds, illustrating the tradeoff rather than establishing an optimal target.

![Selective closure comparison](selective/analysis/summary.png)

All strategies run in a fixed order (original, all-short, index-short); post-contact arm deadline timing can vary. The data in `selective/trials.csv`, `selective/frames.csv`, `selective/analysis/pairs.csv` and `selective/analysis/summary.csv` retain failures, measured forces, friction indicators, individual capture eligibility and qualified outcomes. No active adaptive contact controller was introduced: a force-aware rule needs separate limits, shadow and active comparisons, and fresh validation before it could be considered.

## Reproduce

Run from the repository root in the project Python environment:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python -m experiments.matched_contact_audit --seeds 1411 1412 --cases 0 1 2 --profiles normal noisy --output-dir runs/digit_contact
python -m experiments.analyze_matched_contact --runs runs/digit_contact --output-dir runs/digit_contact/analysis
python -m experiments.selective_proximal_study --seeds 1421 1422 --cases 0 1 2 --profiles normal noisy --output-dir runs/selective_proximal
python -m experiments.analyze_selective_proximal --runs runs/selective_proximal --output-dir runs/selective_proximal/analysis
```

To watch all three strategies on the same newly recorded first-contact state, without saving a video:

```powershell
python -m experiments.view_selective_proximal --seed 1421 --case 1 --profile normal --policy all --speed 0.25
```

The program simulates all branches first, then cycles through them in the MuJoCo window; the terminal identifies each branch. If the captured arm plan is not accepted, it stops rather than showing an unmatched comparison. The window shows physical motion, not the force curves. Because it records a new baseline, playback may differ from the saved CSV.

These are causal matched simulations at first contact, not a hardware or real-time certification. Next, consider keeping enough middle/ring travel for support while limiting their **early velocity or torque** based on completed contact signals, then test the controller against a shadow condition on fresh, first-contact-matched throws. Measure relative slip explicitly, contact forces, retention and arm/hand limits, and separately address arm-buffer computation time and actual stroke. No machine learning is used.
