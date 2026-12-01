# Acceleration timing: rock seed 1402, case 4

This fixed-timing rerun instruments existing shadow, active and shadow-repeat
branches. It does not change the controller. Each saved frame provides arm
velocity after a 2 ms step; acceleration is the difference of consecutive
velocities divided by 2 ms, using the same seven joints and units as the
project's peak-acceleration score. The very first physics step has no saved
predecessor and is omitted. The recorded peak matches the simulator's reported
peak to 1e-7. This is finite-step simulated acceleration, not a calibrated
instantaneous hardware acceleration; impact peaks can depend on timestep and
contact model.

Pre-step time 0 ms is the step in which first hand contact is detected. The
alternative wrist plan is selected at 400 ms; `after_selection` begins at
402 ms. For shadow, selection is observed but the plan is not applied.

| Phase | Shadow peak | Active peak | Active peak joint |
| --- | ---: | ---: | ---: |
| Before first contact | 3.776 rad/s² | 3.776 rad/s² | 6 |
| First contact step | 11.656 rad/s² | 11.656 rad/s² | 6 |
| After first step, before adjustment | 3.692 rad/s² | 3.692 rad/s² | 6 |
| After selection | 0.060 rad/s² | 2.278 rad/s² | 4 |

Only the first-contact step exceeds the 4 rad/s² project limit in the observed
trace. Joint 6 acceleration there is -11.656 rad/s². The active plan starts
hundreds of milliseconds later, so it cannot explain that earlier peak. This
timing is consistent with an impact-related response, but the trace alone
does not decompose acceleration into contact and actuator contributions or
prove a mechanism. Shadow and active both reproduce the previous held,
qualified and peak values. All three frame traces are byte-identical to the
archived extended-screen traces; this is not proof of identical hidden state.

`*_acceleration.csv` contains all recorded 2 ms steps and per-joint values;
`phase_summary.csv` gives per-phase peaks and over-limit step counts;
`peaks.csv` includes the original outcomes. The plot uses English labels.
Earlier related project results and impact-aware control references are in
`results/contact_accel/README.md`. The result is one selected case; broader
tests and a contact/actuation decomposition are needed before changing the
controller or drawing general causal conclusions.

From the repository root:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
& 'D:\test code\.venv\Scripts\python.exe' -m experiments.hold_acceleration_timeline --seed 1402 --case 4 --shape rock --output-dir runs/hold_acceleration_1402_4
```
