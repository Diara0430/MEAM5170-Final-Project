# Why did contact-phase feedback lose support?

## Method

Re-capture the two previously observed regression conditions (1901/case 3/noisy and 1902/case 0/normal), twice each. A capture records new planner outputs, deadline decisions and actuator commands; these are **not** the exact archived prior trajectories. Branch original, original-repeat, shadow, and active contact-phase feedback from the same captured run. The recorded first-contact `qpos`, `qvel`, actuator activation and controls matched exactly in all 16 branches. This does not match all MuJoCo solver-internal or Python controller states. Post-contact feedback/deadline behavior is live; some deadline counts differ.

The observer records each digit's simulated normal load, contact-point tangential relative-speed estimate, middle/ring proximal joint angle, speed, generalized actuator torque and object center relative to the palm. Force is taken from the just-completed physics step; contact-point velocity uses generalized velocity saved before that step. In the 2 ms model, tangential CSV timestamps refer to the step start, while digit and joint CSV timestamps refer to the post-step state; plots add one time step to the tangential timestamps. These are model diagnostics, not calibrated hardware force or slip measurements. The loaded-contact threshold is 0.02 N per contact. Tangential velocity can include rolling or contact-point migration; a friction ratio does not establish friction shortage by itself.

## Findings

All four captures were accepted and contacted the hand. Original, repeat, and shadow held in all four. Active feedback held in one and failed in three; this is a focused regression investigation, not an overall success-rate estimate. Each comparison shares a newly captured first-contact state, not a shared state across different captures. Normal/noisy scenarios and actual timing are not independent hardware tests.

| Capture | Original held | Active held | First stable opposition, original / active | Last loaded contact within 0–800 ms, original / active |
| --- | ---: | ---: | ---: | ---: |
| 1901, case 3, noisy, 1 | Yes | No | 188 / 182 ms | 800 / 236 ms |
| 1901, case 3, noisy, 2 | Yes | Yes | 172 / 178 ms | 800 / 800 ms |
| 1902, case 0, normal, 1 | Yes | No | 166 / none | 800 / 228 ms |
| 1902, case 0, normal, 2 | Yes | No | 164 / 174 ms | 800 / 254 ms |

The final loaded-contact times are measured only in the first 800 ms; 800 ms means load was still recorded at that cutoff, not that support ended then. `stable_opposition` is the existing geometric and 6 ms persistence proxy, not a guarantee of force closure. In two failed active branches it briefly became true and then disappeared: 1901/capture 1 from 182 to 190 ms, and 1902/capture 2 at intervals between 174 and 194 ms. Thus detecting this proxy once is not sufficient to establish lasting retention. A different captured state for the same 1901 condition was held by both policies.

For 1901/capture 1, the active branch's final detected loaded contacts in the 800 ms window were ring at 94 ms, palm at 210 ms, and middle at 236 ms, with no later loaded contact before floor contact. The original branch still had middle and palm loads at 800 ms. This is an observed contact sequence; phase lag altered the whole trajectory and cannot alone establish why the contacts separated.

Across these focused replays, both original and active branches reached 0.95 N m peak absolute generalized actuator torque on both measured proximal joints in the first 300 ms. The simulated joint limit and contact model affect this result; changing a reference rate did not guarantee lower actual peak torque. In 1901/capture 1 the largest recorded middle/ring contact-point tangential speeds in the first 300 ms occurred at step-start 4 ms, and their values were identical to recorded precision in original and active: 2.96 and 2.62 m/s respectively. Those peaks describe this simulation and do not prove a particular contact was sliding or explain all later motion. Delayed feedback cannot change earlier contact dynamics retroactively.

These four targeted captures show that transient opposed support and loss of later load deserve closer attention. They do not establish universal causality, real-hardware safety, or an improved controller. The experimental feedback remains disabled by default. A next experiment should compare a persistence-aware recovery or support-maintenance rule against shadow and original using first-contact matching, per-contact relative motion, timing controls and new launch/shape conditions before considering use.

## Reproduce

```powershell
cd 'C:\Users\gaoqi\Documents\GitHub\MEAM5170-Final-Project'
$env:OPENBLAS_NUM_THREADS='1'
$env:MPLBACKEND='Agg'
& 'D:\test code\.venv\Scripts\python.exe' -B -m experiments.phase_loss_audit --seed 1901 --case 3 --profile noisy --captures 2 --output-dir results/my_phase_loss
& 'D:\test code\.venv\Scripts\python.exe' -B -m experiments.analyze_phase_loss --input-dir results/my_phase_loss --output-dir results/my_phase_loss/analysis
```

Every capture directory contains digit, tangential, and joint CSVs for all four branches and an English comparison figure. `analysis/events.csv` contains bounded-window event summaries and `pairs.csv` retains all branches. No viewer, video, or machine learning is used.
