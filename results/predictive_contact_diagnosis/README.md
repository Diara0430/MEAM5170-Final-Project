# Predictive contact diagnosis (development)

Four original shapes, eight throws, seeds 1301–1304: 128 realizable fixed-timing trials.
An evaluator-only callback copies the shadow and true object poses after the same simulation step
at first model-predicted contact and at first true hand contact. The callback does not supply
true state to the controller. A timestamp is the step-start time; time differences are quantized
at 2 ms. Orientation error is the quaternion geodesic angle. The model shadow contains the
measured robot state and a predicted object state, not independent future ground truth.

All 128 reruns exactly matched the archived baseline for accepted, contacted, held, qualified,
first-contact time and peak acceleration. This does not establish bitwise equality of every
unrecorded state. All had both true and predicted contact. At predicted contact, the median model
position error was 0.912 mm and the median orientation error 2.051 degrees. Predicted-minus-actual
onset ranged from -4 to +2 ms, median 0 ms. Position-error Spearman rho with first-contact
acceleration was 0.269 (unadjusted p=0.0021); orientation-error rho was 0.175 (p=0.0487), and
signed onset-error rho was 0.210 (p=0.0173). See [correlations.csv](correlations.csv) for all
metrics and `runs/predictive_contact_diagnosis/` for individual trials.

These are exploratory associations, with multiple metrics tested, repeated shapes and throws,
and no correction for dependence or multiple comparisons. They do not establish that reducing
any one error causes lower acceleration. The post-step pose error is diagnostic and includes the
step's contact dynamics. This study does not itself improve the controller and does not test
fresh confirmation seeds.
