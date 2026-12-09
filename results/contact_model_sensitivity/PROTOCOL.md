# Contact model sensitivity: protocol

Whole-flight paired simulations use the existing final realizable controller and fixed decision
clock. Four original shapes plus ball in calm/steady wind, seeds 4001–4004 and cases 0–3, are
run for five settings, 480 simulations in total. The same generated throws, camera noise and
wind seed are used within each pair; each variant builds a fresh model. These are sensitivity
samples, not independent confirmation seeds for a newly selected controller.

The variants modify hand and projectile contact geometries before launch: baseline, NoSlip=5,
positive-format solref time constant 0.01 s with timestep 0.5 ms, and sliding friction of both
hand and projectile multiplied by 0.75 or 1.25. Explicit hand/projectile contact pairs trigger an
error instead of being silently overlooked. Changes can also affect projectile-floor contacts.
The 0.01 s/0.5 ms condition changes two factors and the control discretization together, so it
cannot establish a separate stiffness or time-step effect or prove numerical convergence.

Prespecified outcomes are the existing held and qualified metrics and paired lost/gained counts
with exact McNemar p-values, by task and wind. There is no wait-for-touch comparator in this
experiment: the data cannot establish whether predictive contact beats waiting. A drop test should
measure impact speed, peak force, contact duration, penetration and rebound using the intended pad
and object, compare multiple trials to `experiments/drop_calibration.py`, and independently test
friction and held-out impact speeds. Simulated contact values are not calibrated hardware values.
