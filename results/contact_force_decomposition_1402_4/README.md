# First-contact acceleration decomposition: rock 1402/4

At the first hand-contact step, record the solved MuJoCo generalized forces
and use copied simulator data to apply the same `implicitfast` integration
operator separately to each force group. The live simulation, controls and
contact solve are unchanged. The project score uses finite-step acceleration
`(v_after - v_before) / 0.002`, not the continuous `qacc` value.

The contribution of the object-hand constraint is isolated by selecting the
solver rows belonging to projectile contacts against hand geoms and applying
`mj_mulJacTVec`. Other constraints include every remaining solved constraint.
The inertia/integration operator acts on all generalized degrees of freedom;
the displayed numbers are their combined contributions to arm joint 6.

| Force group at first contact | Contribution to joint 6 finite-step acceleration (rad/s²) |
| --- | ---: |
| Object-hand contact constraints | -23.323 |
| Actuation from all model actuators | +11.484 |
| Passive forces | +3.803 |
| Negative bias force (gravity, Coriolis, etc.) | -8.545 |
| Other constraints | +4.925 |
| Other smooth forces and integration baseline | approximately 0 |
| **Total** | **-11.656** |

These are signed, coupled contributions to one solved state. They show that
the contact term is substantial at that state; they are **not** a causal
counterfactual. Removing or changing contact would change the solved forces,
motion and controller response. The five hand-object contacts include palm,
two finger-link locations and another finger link; their individual contact
forces are in `contacts.csv`. The model uses ideal state information and
simulated contact parameters, not validated physical hardware forces.

The implicit contribution sum reconstructs the original seven-arm-joint
finite-step acceleration to within 3e-14 rad/s². Replaying the unmodified
integrator on a copied state matches exactly. The usual continuous mass-matrix
decomposition differs from finite-step acceleration by up to 51.25 rad/s² on
the arm in this case; it must not be used as a direct attribution for this
score. The continuous mass-equation residual is 0.00040 rad/s² on the arm and
0.162 over all model DOFs; it is reported rather than hidden. See the official
[MuJoCo numerical integration documentation](https://mujoco.readthedocs.io/en/stable/computation/).

All three rerun policy frame files are byte-identical to the previous screen;
held and qualified outcomes are unchanged. `joint_terms.csv` contains the
seven-joint decomposition, `contacts.csv` the modeled contact forces, and
`diagnostics.csv` the reconstruction checks. This is one selected example,
not evidence of general performance or an experimentally validated buffer.

From the repository root:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
& 'D:\test code\.venv\Scripts\python.exe' -m experiments.first_contact_force_decomposition --seed 1402 --case 4 --shape rock --output-dir runs/contact_force_decomposition_1402_4
& 'D:\test code\.venv\Scripts\python.exe' -m unittest experiments.test_first_contact_force_decomposition
```
