# Sensitivity to brief finger-contact gaps

This is a post-hoc analysis of archived 2 ms MuJoCo traces. It does not alter
the simulated motion, controller, existing `held` score, or the project success
criterion. The alternatives change only the maximum allowed duration of any
one uninterrupted raw finger-contact gap after 300 ms. The other existing
conditions (accepted capture, no floor contact and at most 25 mm maximum
object-palm displacement) remain in place. They are project-specific proxies,
not proof of force closure or permanent retention.

The study includes 14 recorded policy branches: the box and rock material
traces, one archived and one later recaptured 2002/5 pair, and three 2003
case pairs. They are selected cases, not an independently sampled success-rate
dataset; the 2002 recapture is not independent of the earlier experiment.
The long-hold archive contains accepted captures, so acceptance is assumed
for those legacy records. All reconstructed strict scores match the archived
`held` fields. Traces cut short without floor contact are marked unknown rather
than assumed held. A gap open when recording ends is right-censored.

| Maximum tolerated duration per gap | Branches whose post-hoc classification changes |
| ---: | ---: |
| 0, 2 or 4 ms | 0 of 14 |
| 8, 10 or 20 ms | 1 of 14 |

The one changed branch is rock 1306/6 shadow. It has one four-sample gap at
1056–1062 ms (8 ms at the 2 ms sample interval), and one single-sample gap at
1162 ms. Contact returns at 1064 and 1164 ms respectively. Over the 200 ms
following each return, the largest object-center movement relative to the
return-time palm-frame position is 0.136 and 0.016 mm; no floor contact occurs
in either follow-up. The full recording ends at 2300 ms without floor contact,
with running maximum drift 5.912 mm. These observations do not prove force
closure, continuous surface contact, stability beyond the recording, or real
hardware performance. The small sample and 2 ms resolution do not justify
choosing an 8 ms tolerance as a new default.

The long-hold 2003/1 active branch has an open finger gap through its recorded
floor impact; its measured duration is a lower bound and changing the tested
gap tolerances cannot make it pass. The long-hold old 2002/5 original and both
box 1305/0 branches fail the separate 25 mm drift condition.

`cases.csv` contains each branch and its scores. `gap_events.csv` contains
individual gaps and, where available, the 200 ms relative-position follow-up.
The follow-up uses relative center translation, not surface slip; it is only
computed from the material traces that include palm-frame object position.

From the repository root:

```powershell
& 'D:\test code\.venv\Scripts\python.exe' -m experiments.finger_gap_sensitivity --material-inputs results/material_patch_audit/box1305 results/material_patch_audit/rock1306 --long-inputs results/long_hold_audit/old_2002 results/long_hold_audit/new_2002_1 results/long_hold_audit/new_2003 --output-dir results/finger_gap_sensitivity
```
