# Catching demonstrations and paired replay

These commands run from this directory in the group checkout. Use 64-bit Python 3.12 and a virtual environment.

```sh
python -m pip install -r requirements.txt
python run.py doctor
python run.py fixed --seed 16821 --shots 1 --output results/fixed.json
python run.py mobile --seed 18891 --shots 1 --output results/mobile.json
python run.py dual --seed 15101 --family burst --blocks 1 --output results/dual.json
python run.py shape --object can --seed 21041 --cases 0 1 --output results/can.json
```

The fixed and mobile demos use 2.5 s launch slots. Removing `--shots 1` runs the full sequence. The `dual` demo uses two independent cart-mounted arms, delayed ball tracks, and arrival-margin assignment. Add `--plan-only` to inspect a demo's seeded launch sequence before running physics.

## Reproducible demonstration timing

For the fixed-ball, single-cart and shape demos, `--timing fixed` makes the decision clock
deterministic; `--timing measured` is the original default. `--fast-demo` enables optional
solver-setup and probe-allocation optimizations. For example:

```sh
python run.py fixed --seed 16821 --shots 1 --timing fixed --fast-demo --output results/fixed.json
python run.py shape --object box --seed 21041 --cases 0 --timing fixed --fast-demo --output results/box.json
```

Fixed timing is suitable for repeatable recording, but assumes the controller meets deadlines and
does not demonstrate real-time hardware performance. For an explicit per-call timing diagnostic,
add `--profile-times` under fixed timing. The dual-cart mode is not covered by this timing option.
Only the documented default one-shot ball and box fixtures were checked for repeatability; other
policies can contain additional deadline-aware components and need separate validation.
See [the timing experiment](../../results/demo_timing_optimization/README.md) for fixed-clock
equivalence checks, measured-deadline outcomes and hardware/software assumptions.

## The 234-slot single-cart comparison

```sh
python run.py mobile-paired --episodes-this-run 1 --output results/mobile-paired.json
python run.py mobile-paired --output results/mobile-paired.json
```

The first command runs all three controllers on one sequence. The second resumes that same file and finishes the 18 seeds (23201 through 23218), each with 13 scheduled throws. Use one process per checkpoint file. `--self-test` checks the experiment wiring without stepping the physics.

The three cells are bias-compensated PD with the original contact model, inverse dynamics plus planned joint velocity with the same contact model, and that full tracker with finger contact stiffness reduced by 25% at fixed damping. The common MPC plans from delivered camera measurements. This experiment reproduces the poster protocol. The separate `mobile` demo uses the earlier plan-gated tactile hand demonstration. Plan and servo decisions in the mobile comparisons use measured 20 ms and 2 ms deadlines; published counts refer to the archived run and can vary with machine load and solver build.

## Source and models

The simulator sources required by these entry points are under `runtime/`. The runner reuses 22 unchanged Python modules and 22 robot model or license files from the pinned team revision. The digest list is in `shared_files.json`. Each invocation builds a private temporary runtime, preserving the team's root controllers and scene code. Output paths are relative to the caller’s working directory.

The shared assets include UFACTORY xArm7 (BSD 3-Clause), LEAP Hand (MIT), and the Mink xArm7/LEAP assembly reference (Apache 2.0). [Team model assets and license notices](https://github.com/Diara0430/MEAM5170-Final-Project/tree/41e2bb1894df4364366cec627246ff02d7a0167f/scene_setup/models)
