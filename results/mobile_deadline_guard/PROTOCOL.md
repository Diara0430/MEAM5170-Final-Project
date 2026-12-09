# Mobile deadline guard: fixed protocol

A single optional candidate is fixed before inspecting development aggregates. Starting from the
existing wind-estimate + predictive-contact + base-request policy, when a new delivered estimate
makes the existing planned stop later than the updated crossing minus 150 ms, the controller aborts
the catch, cancels pending arm plans, requests an arm braking reference and replaces the cart
reference with a sampled-feasible stop from measured position and velocity. If no candidate
reference fits, it commands a hold at measured position and explicitly logs infeasibility. This
is intentionally conservative: it can sacrifice an otherwise successful catch. No learning is
used, and the default-off path remains unchanged.

A reference trajectory is constrained at 81 samples and is not a guarantee on continuous-time
or physical cart motion. The policy does not certify the requested full displacement; it rejects
the intercept when the earlier deadline invalidates the prior plan. A late or changing forecast
can make any predeclared stopping deadline impossible. First accepted MPC plans are not treated as
successful after an abort; physically-held objects and official held/qualified scores remain distinct.
The implementation uses only available estimates and measured robot state.

Development: six existing seeds 44001–44006, 4 wind profiles, 3 continuous slots per profile,
both baseline and guard, with same seed, launch tape, sensor noise and wind. A single smoke on
seed 44001 strong was performed before this plan; no candidate parameters were changed afterward.
Record all slots, including unlaunched, paired held and qualified, guard activations, planned-stop
feasibility, actual cart speed and requested-goal error near both predicted and actual deadlines.
Report process CPU per solver call separately. Confirmation is fixed in advance as the same
comparison on fresh seeds 874201–874212, searched against `results/` CSV, JSON and Markdown for
isolated seed tokens before the confirmation. No retuning after confirmation. P values are
per-slot descriptive only: continuous slots within a sequence are not independent and multiple
profiles are compared. A candidate is not adopted if it does not meet its stated goal or has an
unacceptable loss of held catches.
