# Sensitivity of contact association in two catches

This reruns box seed 1305 case 0 and rock seed 1306 case 6 using the same
controller, with four observer-only settings: greedy matching at 1, 2 and
4 mm, and maximum-cardinality/minimum-total-distance assignment at 2 mm.
These are alternative plausible associations, not verified identities. The
2 mm greedy setting is the original observer. Five 200 ms windows (600 to
1600 ms) and all five hand groups are reported in the summary CSVs.

Each policy's trial outcomes and recorded `frames.csv` are byte-identical
between settings (trial comparison excludes diagnostic patch-row counts).
Box shadow/active both have `held=0`; rock shadow has `held=0` and active
`held=1`. These are two scenarios, not a general success-rate experiment.

For the previously examined middle-finger contact group, 1000–1200 ms after
first contact (only tracks at least 10 samples old):

| Object / policy | Greedy 1 mm | Greedy 2 mm | Greedy 4 mm | Optimal 2 mm |
| --- | ---: | ---: | ---: | ---: |
| Box / shadow | 2.006 mm | 2.006 mm | 2.657 mm | 2.006 mm |
| Box / active | 1.772 mm | 1.772 mm | 1.772 mm | 1.772 mm |
| Rock / shadow | 0.078 mm | 0.078 mm | 0.098 mm | 0.078 mm |
| Rock / active | 0.510 mm | 0.510 mm | 0.510 mm | 0.510 mm |

Numbers are medians over contact-point/time rows, not per-trial independent
measurements. Track population can change with the rule: box shadow's
established rows in this window change from 575 at 2 mm to 584 at 4 mm. The
window and group come from the previous audit; the largest changes across
windows should not be interpreted as pre-registered effects. In this example,
global assignment at 2 mm leaves these displayed medians unchanged, but the
4 mm threshold changes two shadow medians. Neither result validates the
physical correctness of an association, and anchor separation is not a
direct measure of accumulated slip. The result does not justify a controller
change or a claim of improved retention.

Run from the repository root, changing the shape, seed and case for the rock:

```powershell
& 'D:\test code\.venv\Scripts\python.exe' -m experiments.contact_association_sensitivity --shape box --seed 1305 --case 0 --output-dir results/association_sensitivity_box_run
```

The script generates complete raw traces in its chosen output directory;
only compact summary CSVs are archived with this report.
