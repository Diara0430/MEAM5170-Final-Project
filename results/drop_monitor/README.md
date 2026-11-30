# Cuboid drop and retention monitor

## What it observes

The monitor reads the just-completed simulation step and never supplies feedback to the controller. It records floor contact, finger contact, object-center displacement and orientation relative to the palm. The existing simulation defines its hold phase beginning 0.3 s after first contact and normally ends 2.3 s after first contact; it stops early on floor contact. During the hold phase, this monitor reports the maximum cumulative center displacement, largest orientation change, and total/longest finger-contact gap. It records the first time displacement exceeds 25 mm, the existing hold threshold. A finger-contact gap is an indicator, not proof of a fall. Ground contact after hand contact is reported separately from a missed catch reaching the ground before hand contact.

The 25 mm displacement threshold is the project's existing criterion, not a universal safety guarantee. Relative center displacement and orientation are not contact-point slip velocities or friction measurements. A 2.3-second observation cannot prove the object will never fall. Instrumentation and measured control deadlines can affect the outcome of repeated real-time runs; compare runs only with appropriate timing controls.

## Two example reruns

| Seed / case / profile | Contacted floor after hand contact | Observed after contact | Max hold drift | Longest finger gap | Held / qualified |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1701 / 0 / normal | No | 2.30 s | 13.14 mm | 0 ms | 1 / 0 |
| 1701 / 3 / normal | Yes | 0.656 s | 750.92 mm | 358 ms | 0 / 0 |

In case 0, maximum orientation change during hold was 13.39°. In case 3, floor contact occurred at simulation time 1.818 s; the run ended at that event, so its 2.3-second window is incomplete. Large drift in this failed catch includes the period when the object left the hand; it should not be interpreted as sliding at an individual contact. Prior runs of case 0 showed different `qualified` results, so this report does not assume repeatability or identify the cause.

## View and record

```powershell
cd 'C:\Users\gaoqi\Documents\GitHub\MEAM5170-Final-Project'
& 'D:\test code\.venv\Scripts\python.exe' -B -m experiments.view_box_catch --seed 1701 --case 0 --speed 0.25 --output-dir results/drop_watch_case0
```

The viewer replays in-memory frames after simulation. Its English overlay shows current recorded floor/finger contact and hold-phase peak drift and rotation. The terminal prints the full-run summary. The optional output directory receives `frames.csv` (physics-step monitoring), `summary.csv`, and an English `retention.png`; it does not save a video. Existing files with those names in the chosen directory are overwritten. For the falling example, use `--case 3 --output-dir results/drop_watch_case3`. Add `--headless` to check the monitor without opening a window.

The viewer uses the regular pose/original-grasp cuboid trial, not the experimental checked solver. No machine learning is used.
