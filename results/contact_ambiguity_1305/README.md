# Contact-association ambiguity in one box catch

This instrumented rerun uses the existing `MaterialAudit` and controller with
seed 1305, case 0. It counts candidate edges before the existing greedy
association. Candidates require the same hand geometry and at most 2 mm of
motion in each body's local coordinates. A step is potentially ambiguous if
any previous or current contact has more than one candidate. Multiple edges
do not establish a wrong match or a physical contact identity.

| Policy | Steps with competing candidates (400–1600 ms) | Current point samples with multiple prior candidates | Held |
| --- | ---: | ---: | ---: |
| Shadow | 591 / 601 | 2373 / 8710 | 0 |
| Active | 526 / 601 | 1949 / 6943 | 0 |
| Shadow repeat | 591 / 601 | 2373 / 8710 | 0 |

Each step is a 2 ms sample, not an independent trial. The observer looks only
at contacts with normal force >= 0.02 N. The two larger counts are different
denominators: time steps versus contact-point samples. The repeat's trial and
patch CSV files are byte-identical to those from the preceding uninstrumented
experiment, as are the shadow and active trial and patch CSV files. This
supports that the instrumentation did not alter these recorded outcomes.

In the active trial, recorded displacement first exceeds 25 mm at 1252 ms
after first contact, within the association audit window. In the shadow trial,
it first exceeds 25 mm at 1944 ms, outside that window. Neither trial records
floor contact through the final sampled time of 2300 ms. Both have `held=0`,
but the displacement threshold is not direct evidence of floor impact. This
single paired case cannot establish whether ambiguous matching causes a drop or
whether active control is generally worse; true identities are unavailable.

`ambiguity.csv` contains the number of candidates and the minimum difference
between the two nearest costs for current points with multiple candidates.
Distances and gaps quantify geometric matching ambiguity, not physical slip.
No controller was changed. Comparing alternative plausible associations and
their effect on reported anchor statistics is a useful next step.

Run from the repository root:

```powershell
& 'D:\test code\.venv\Scripts\python.exe' -m experiments.contact_match_ambiguity_audit --seed 1305 --case 0 --shape box --output-dir results/contact_ambiguity_1305
```
