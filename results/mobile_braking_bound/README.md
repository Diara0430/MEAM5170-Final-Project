# Mobile cart: optimistic braking-time diagnostic

This is an offline re-analysis of the existing 12 strong-wind `all` sequences and 36 scheduled
slots in `runs/mobile_integration/deadline/`; it does not change or test a controller. It uses
logged speed and updated predicted crossing time at camera updates. For each slot, record the
first sample where the existing planned stop is later than `crossing - 0.15 s`. Also scan all
pre-deadline samples with a planned stop for a necessary kinematic condition:
`max(0, speed - 0.02 m/s) / 6.2 m/s² <= time remaining`.

The 6.2 m/s² number is the existing trajectory planner's nominal acceleration limit, used here
as an assumed optimistic bound on speed reduction; it is not a demonstrated physical braking
capability or an actuator guarantee. With 36 slots, 25 have at least one planned stop later
than an updated deadline. At their *first* such samples, none fails this idealized braking-time
condition; across all pre-deadline samples, one slot has one sample that fails it. The diagnostic
is at the 20 ms camera cadence and treats equality and numerical tolerance as shown in the script;
it excludes samples after the current estimated deadline and says nothing about the unknown true
future crossing or final requested displacement. A deadline revision can itself arrive too late.

Therefore an early replan/braking candidate is worth testing, but these counts do not show that it
will physically stop in time, reach the full requested goal, preserve arm stability or successfully
abstain. The existing controller and baseline conclusion remain unchanged. Next: implement an
opt-in measured-state stopping policy with a pre-contact no-intercept/abstention path, then validate
physical velocity and displacement at independently chosen true and predicted deadlines using
fresh sequence-level trials. Keep the existing coupled cart dynamics in the arm prediction.

[Per-slot audit](audit.csv); original deadline results:
[mobile integration](../mobile_integration/README.md). Reproduce from the repository root:

```powershell
python audit_mobile_braking_bound.py --input runs/mobile_integration/deadline --output runs/mobile_braking_bound/audit.csv
```
