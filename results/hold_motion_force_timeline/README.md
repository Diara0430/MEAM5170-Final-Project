# Object motion and contact timeline: two paired catches

This is a post-processing study of the existing dense MuJoCo recordings for
box seed 1305 case 0 and rock seed 1306 case 6. It does not change or rerun
the controller. Shadow and active use the same initial throw within each case;
two cases cannot establish population-level effects or causation.

`events.csv` records first contact gaps, maximum-relative-drift threshold
crossings and floor contact. `window_summary.csv` contains 200 ms windows,
normal-force medians for each group, and tangential-speed medians **only on
steps with a loaded contact** (normal >= 0.02 N). The accompanying loaded-step
count is essential: absent contact is not a zero tangential speed. The motion
observer records the pre-step time and the frame observer the post-step time;
the script aligns them using the 2 ms simulation step. Recorded forces are
MuJoCo contact-solver outputs and are not measurements from a physical hand.

## Selected observations

* Box: active first exceeds 25 mm maximum relative drift at 1252 ms; shadow
  at 1944 ms. Neither reaches the floor during the recorded 2300 ms. In the
  1200–1400 ms window, active middle-finger normal-force median is 0 N and
  its speed is defined for 13 of 100 steps; shadow has a median of 19.8 N
  and speed is defined for all 100 steps. At the same time the active median
  running maximum drift is 32.2 mm versus 16.8 mm in shadow. These contacts
  are recorded concurrently, not proven to cause the drift difference.
* Rock: both have the same final running maximum drift of 5.91 mm and no floor
  contact. Shadow has five steps without any finger contact after 300 ms:
  four consecutive samples at 1056–1062 ms and another at 1162 ms. Active
  has none in the recorded window. The existing `mpc_ball_catch.py` scoring
  requires uninterrupted finger contact after 300 ms, so the shadow case
  is classified `held=0`; this does not mean it fell onto the floor. The
  active case is classified `held=1`.
* Rock, 1000–1200 ms: middle normal-force medians are 0.118 N (shadow) and
  0.614 N (active). Tangential-speed medians on loaded middle-contact steps
  are 0.00150 m/s (83 steps) and 0.00175 m/s (100 steps), respectively.
  These values do not identify slip by themselves.

The running maximum drift is measured relative to the object-palm position
at the start of the hold window. Rotation is relative to its orientation at
300 ms. Plots use a symmetric-log force and speed scale to show small and
large values; the speed line has gaps when the contact is unloaded. See the
individual input trace for full details. Large simulated forces should not be
interpreted as validated hardware forces without model calibration.

Run from the repository root:

```powershell
& 'D:\test code\.venv\Scripts\python.exe' -m experiments.hold_motion_force_timeline --inputs results/material_patch_audit/box1305 results/material_patch_audit/rock1306 --output-dir results/hold_motion_force_timeline
```
