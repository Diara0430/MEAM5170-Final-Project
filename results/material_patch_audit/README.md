# Persistent local contact-patch audit

## Goal

This diagnostic follows potential contact patches using both object-local and hand-link-local coordinates. It complements `results/hold_dense_contact`, where force-weighted relative velocities were integrated across whichever solver contacts existed at each step. No controller command is changed and no machine learning is used.

For each loaded point (normal force >= 0.02 N), the point's coordinates are recorded in the object body and contacting hand body. Between consecutive 2 ms solver steps, a contact can match at most one previous contact if the hand geom is unchanged and **both** local-coordinate distances are <= 2 mm. Greedy closest matching is used, so correspondence can be ambiguous when several contact points occupy the same patch. A missing contact ends a track immediately. Each new track stores the two coincident solver-point coordinates as body-fixed anchors.

For each track, transform the two starting anchors by their current rigid-body poses and project their separation onto the current contact tangent plane. This is an ideal-model anchor-separation estimate while the patch remains associated. It is different from integrating a force-weighted speed across changing contact sets. The initial MuJoCo contact point can be a midpoint in a compliant penetrating contact, so these body-fixed anchors are not guaranteed to lie on real material surfaces. A retained association may still switch material points, particularly with multi-point manifolds, and track termination may reflect numerical solver point changes. No binary stick/slide classification is claimed.

`anchor_tangent_mm` is the magnitude of relative tangential anchor separation from the beginning of that track. `object_migration_mm` and `finger_migration_mm` are distances from the current solver point's local coordinates to the corresponding starting local anchor. Migration can occur during rolling, sliding or contact-point reassociation. Both quantities require the patch to be associated, and neither alone proves material slip. Contact force, geometry and poses are exact simulation data, without sensor noise or calibration.

Contacts are recorded at every 2 ms step from 400 through 1600 ms after first contact, with step-start timestamps. Summaries use 200 ms windows and describe middle-finger points whose tracks have at least ten consecutive samples (approximately 20 ms), with point rows and unique sampled steps separately reported. Medians weight each retained point-step equally and points within a step are correlated. The 2 mm matching threshold and 20 ms inclusion threshold are exploratory assumptions.

## Results

The pilot uses the prior selected rock 1306/6 and box 1305/0 conditions, normal observation, each with shadow, active and shadow-repeat. The shadow and active held outcomes reproduce the prior results. These are two targeted cases; the rock shadow fails the project's strict finger-contact criterion while active passes, and both box branches fail that criterion. No generalization is claimed.

Middle-finger values during 1000–1200 ms after first contact:

| Case | Policy | Loaded steps / 100 | Steps with a >=10-sample track | Median anchor tangential separation | Median object-point migration |
| --- | --- | ---: | ---: | ---: | ---: |
| Rock 1306/6 | Shadow | 82 | 67 | 0.078 mm | 0.053 mm |
| Rock 1306/6 | Active | 100 | 100 | 0.510 mm | 0.247 mm |
| Box 1305/0 | Shadow | 100 | 100 | 2.006 mm | 3.957 mm |
| Box 1305/0 | Active | 100 | 100 | 1.772 mm | 2.231 mm |

In rock during 1200–1400 ms, the shadow had middle-finger load at 65/100 samples but no associated track reaching ten consecutive samples in that window; active had 99 loaded samples and 90 samples with such a track. This indicates the matching algorithm sees more interruptions or contact-manifold changes in shadow; it does not establish that the real finger repeatedly lost physical contact. In box during the same window, active had only 12 loaded middle-finger samples and shadow had 100. These coverage differences limit direct comparison of anchor-separation medians.

A 2 mm threshold applies to **each consecutive matching step**, so a track can migrate more than 2 mm over its entire lifetime. The reported anchor separation is not cumulative path length. The per-point rows in `*_patches.csv` preserve track ID, age, group, geom, load, tangential separation and both body-frame migration distances. `window_summary.csv` reports coverage and medians for all five groups; `*_motion.csv`, `*_points.csv`, `*_frames.csv` and `trials.csv` retain the underlying observations and outcomes.

The distinction between rolling and sliding requires contact kinematics and material correspondence, as developed in [rolling-contact modeling for 3D grasping](https://onlinelibrary.wiley.com/doi/10.1155/2011/684034). The present method is a discrete geometric approximation, not a validated classifier. Test association thresholds and missed-contact tolerance against controlled known sliding/rolling trajectories before using these metrics as controller feedback. Further compare intervention choices on independent failed catches with actual deadline and sensing assumptions.

## Reproduce

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python -B -m experiments.material_patch_audit --seed 1306 --shape rock --case 6 --output-dir runs/patch1306
python -B -m experiments.material_patch_audit --seed 1305 --shape box --case 0 --output-dir runs/patch1305
python -B -m experiments.analyze_material_patch --inputs runs/patch1306 runs/patch1305 --output runs/patch_summary.csv
python -B -m unittest experiments.test_material_patch
```

The experiment uses the current local working tree and fixed deadline timing. It does not establish real-time execution or a physical sensor's ability to recover these coordinates.
