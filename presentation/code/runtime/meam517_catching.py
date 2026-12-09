"""MEAM 5170 vision-guided single- and dual-arm catching in MuJoCo."""

import argparse
from contextlib import ExitStack, redirect_stdout
from functools import wraps
from importlib import metadata
import json
import os
import numpy as np
from pathlib import Path
import sys
import time
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / 'submission_defaults.json'
FIXED_POLICIES = ('raised', 'stock', 'yaw12')
MOBILE_POLICIES = ('k75-tactile', 'full20-tactile', 'stock')
DUAL_POLICIES = ('anonymous', 'anonymous-continuity')
FAMILIES = ('burst', 'broad', 'mixed', 'split-wave', 'short-coverage')
OBJECTS = ('box', 'can', 'capsule')
EPS = 1.e-8


def json_scalar(value):
    """Convert NumPy scalar results to standard JSON values."""
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported JSON type: {type(value).__name__}")


def nonnegative_int(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError('Use a nonnegative integer')
    return value


def positive_int(text):
    value = nonnegative_int(text)
    if value == 0:
        raise argparse.ArgumentTypeError('Use a positive integer')
    return value


def config():
    return json.loads(CONFIG.read_text(encoding='utf-8'))


def parser_for(defaults):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    fixed = subs.add_parser('fixed', help='Fixed xArm7 and LEAP hand with spherical objects')
    fixed.add_argument('--policy', choices=FIXED_POLICIES, default=defaults['fixed']['policy'])
    fixed.add_argument('--shots', type=positive_int, choices=range(1, 7), default=6)
    fixed.add_argument('--period', type=float, choices=(2.5, 3.), default=defaults['fixed']['period_s'])
    mobile = subs.add_parser('mobile', help='Single cart-mounted arm and hand with spherical objects')
    mobile.add_argument('--policy', choices=MOBILE_POLICIES, default=defaults['mobile']['policy'])
    mobile.add_argument('--shots', type=positive_int, choices=range(1, 14), default=13)
    mobile.add_argument('--wind-estimate', action='store_true', help='Use wind-gated tracking and bounded fallback')
    mobile.add_argument('--base-request', action='store_true', help='Move the cart only outside the 0.15 m arm radius')
    mobile.add_argument('--base-deadline-guard', action='store_true', help='Abort and request a stop when the cart plan misses a revised deadline')
    mobile.add_argument('--base-locked', action='store_true', help='Keep the cart at its launch pose for arm-only comparison')
    mobile.add_argument('--base-replan', action='store_true', help='Native cart goal, replanned to each updated deadline (opt-in)')
    mobile.add_argument('--predictive-contact', action='store_true', help='Predict contact and delay hand contact sensing by 20 ms')
    mobile.add_argument('--wind-profile', choices=('calm', 'steady', 'gust', 'strong'), default='calm')
    mobile.add_argument('--integration-audit', action='store_true', help='Record base requests, crossing and solve times')
    for key, sub in (('fixed', fixed), ('mobile', mobile)):
        sub.add_argument('--terminal-screen', action=argparse.BooleanOptionalAction,
                         default=defaults[key]['terminal_screen'], help='Use the optional bounded terminal screen')
    dual = subs.add_parser('dual', help='Two carts and anonymous camera-track assignment')
    dual.add_argument('--policy', choices=DUAL_POLICIES, default=defaults['dual']['policy'])
    dual.add_argument('--family', choices=FAMILIES, default=defaults['dual']['family'])
    dual.add_argument('--camera', choices=('clean', 'noisy'), default='clean')
    dual.add_argument('--blocks', type=positive_int, choices=range(1, 7), default=None,
                      help='Burst-family blocks. Other families use their frozen native tape length.')
    shapes = subs.add_parser('shape', help='Fixed arm with a box, can, or capsule')
    shapes.add_argument('--object', choices=OBJECTS, default=defaults['shape']['object'])
    shapes.add_argument('--policy', choices=('pose', 'visual115', 'tactile-stock'), default=None,
                        help='Archived pose, or the matched can-only visual cue and tactile comparator.')
    shapes.add_argument('--profile', choices=('normal', 'noisy'), default=None)
    shapes.add_argument('--cases', type=nonnegative_int, nargs='+', default=[0])
    shapes.add_argument('--trace-dir', type=Path, help='Save diagnostic box timelines; instrumentation can affect measured timing')
    for sub in (fixed, mobile, dual, shapes):
        sub.add_argument('--seed', type=nonnegative_int, default=defaults[sub.prog.split()[-1]]['seed'])
        sub.add_argument('--output', type=Path, help='Save the full launcher and per-throw audit JSON')
        sub.add_argument('--plan-only', action='store_true', help='Compile scene and print fixture with zero simulation steps')
    for sub in (fixed, mobile, shapes):
        sub.add_argument('--timing', choices=('measured', 'fixed'), default=os.environ.get('MEAM_TIMING', 'measured'),
                         help='Decision deadlines: measured wall time (default) or fixed for reproducible comparisons')
        sub.add_argument('--fast-demo', action='store_true', help='Use checked demo allocation and solver setup optimizations')
        sub.add_argument('--profile-times', action='store_true', help='Record per-call timings; fixed decision timing only')
    doctor = subs.add_parser('doctor', help='Verify imports, solver and bundled models without stepping physics')
    doctor.add_argument('--imports-only', action='store_true', help='Skip XML/mesh model compilation and small solver check')
    return parser


def single_score(rows, planned, *, continuous, is_shape=False):
    for row in rows:
        q_ok = bool(row['held'] and row['peak_speed'] <= 1. and row['peak_accel'] <= 4.
                    and row['margin' if continuous else 'joint_margin_rad'] >= 0. and row['force_fraction'] <= 1.000001)
        if bool(row['qualified']) != q_ok:
            raise ValueError('Run results disagreed with the native seven-axis score')
        if continuous:
            forecast = row['forecast_s']
            plan = row['plan_s']
            if plan is not None and (forecast is None or plan < forecast + .020 - EPS):
                raise ValueError('An applied MPC command preceded delivered observation and the 20 ms handoff')
            if row.get('base_move_s') is not None and (forecast is None or row['base_move_s'] < forecast - EPS):
                raise ValueError('A base move preceded the delivered observation')
        elif is_shape:
            camera = row.get('camera')
            plan = row['first_application_s']
            if plan is not None and (camera is None or plan < camera['forecast_s'] + .020 - EPS):
                raise ValueError('An applied object MPC command preceded delivered observation and the 20 ms handoff')
    touched = sum((r['contact_s'] is not None) if continuous else r['contacted'] for r in rows)
    observed = sum((r['forecast_s'] is not None) if continuous else r.get('camera') is not None for r in rows)
    return dict(scheduled=planned, launched=len(rows), observed=observed, touched=touched,
                held=sum(int(r['held']) for r in rows), qualified=sum(int(r['qualified']) for r in rows))


def fixed_trial(args):
    from experiments import fixed_heading_ready as ready
    from experiments import fixed_preshape_tactile_confirmation as fixed
    from experiments import fixed_ready_yaw as yaw
    from experiments.fixed_heading_generalization import ANGLE_BANDS, SPEED_SCALES, plan

    speed_index = (args.seed - config()['fixed']['seed']) % len(SPEED_SCALES)
    fixture = plan(speed_index, seeds=(args.seed,) * (speed_index + 1))
    fixture['launcher'] = fixture['launcher'][:args.shots]
    fixture['groups'] = fixture['groups'][:args.shots]
    if args.policy in ('raised', 'stock'):
        model, setup = ready.calibration()
    else:
        model, setup = yaw.calibrate()
    period = args.period
    with patch.object(ready, 'PERIOD_S', period):
        world, guard = ready.launcher_prefix(model, setup, fixture['launcher'])
    result = dict(platform='fixed', policy=args.policy, seed=args.seed, period_s=period, terminal_screen=args.terminal_screen,
                  scheduled=args.shots, legal_launcher_prefix=len(world), launcher_guard=guard,
                  speed_scale=fixture['scale'], absolute_heading_bands_deg=ANGLE_BANDS,
                  launchers=fixture['launcher'], world_launchers=world, calibration=setup)
    if args.plan_only:
        return result
    if args.policy in ('raised', 'stock'):
        raised = args.policy == 'raised'
        with patch.object(ready, 'PERIOD_S', period), patch.object(fixed, 'PERIOD_S', period):
            run = ready.run_policy(args.seed, fixture['launcher'][:len(world)], True,
                ready_posture=setup['ready_q_rad']['raised_ready'] if raised else None,
                release_reset_type=ready.FixedHeadingReleaseReset if raised else None) if world else dict(
                    rows=[], cadence_failure=None, initial_state_sha256=None)
            ready.annotate(run, 'raised_ready' if raised else ready.BASE, setup, world)
            ready.record_unlaunched(run, fixture['launcher'], guard)
    else:
        with patch.object(yaw, 'PERIOD', period):
            run = yaw.run_tape(fixture, args.policy, setup, world, guard)
    result.update(score=single_score(run['rows'], args.shots, continuous=True), **run)
    return result


def mobile_trial(args):
    from controllers import timing
    from experiments import mobile_plan_gated_confirmation as mobile
    from experiments import mobile_plan_gated_preshape as core
    from experiments.mobile_tactile_material_capture import VideoHand
    from experiments.mobile_material_tactile_factorial import launch_tape
    from experiments.level_observed_catch import UnsafeFrontLaunch
    from experiments.mixed_mobile_observed_catch import prepare_sequence, short_launch
    from experiments.single_arm_pad_numeric_live import material_profile, model_sha256
    from experiments.wide_observed_catch import launch_conditions

    timing.set_mode(getattr(args, 'timing', 'measured'))
    if args.base_deadline_guard and not args.base_request:
        raise ValueError('--base-deadline-guard requires --base-request')
    if args.base_replan and (args.base_request or args.base_locked):
        raise ValueError('--base-replan replaces the native cart controller; do not combine it with --base-request/--base-locked')
    if args.base_request and args.base_locked:
        raise ValueError('Choose either a requested or a locked base')

    tape, groups = launch_tape(args.seed)
    tape, groups = tape[:args.shots], groups[:args.shots]
    model, _, options, _ = prepare_sequence()
    world = []
    guard = None
    for index, (kind, spec) in enumerate(tape):
        try:
            launch = short_launch(model, spec) if kind == 'short' else launch_conditions(model, options['intercept_origin'], spec)
        except ValueError as error:
            if not isinstance(error, UnsafeFrontLaunch) and str(error) != 'Short launch starts too close to the floor':
                raise
            guard = dict(shot=index+1, scheduled_s=index*core.PERIOD_S, reason='insufficient_floor_clearance')
            break
        world.append(launch)
    material = 'finger_k75' if args.policy == 'k75-tactile' else 'full20'
    _, profile = material_profile(model, material)
    result = dict(platform='mobile', seed=args.seed, policy=args.policy, period_s=core.PERIOD_S, terminal_screen=args.terminal_screen,
                  scheduled=args.shots, launchers=tape, groups=groups, launcher_guard=guard, legal_launcher_prefix=len(world),
                  world_launchers=[[entry[0], *[x.tolist() for x in entry[1:]]] for entry in world], material=profile)
    result.update(timing=args.timing, wind_profile=args.wind_profile, wind_estimate=args.wind_estimate,
                  base_request=args.base_request, base_locked=args.base_locked, predictive_contact=args.predictive_contact)
    if args.base_deadline_guard:
        result['base_deadline_guard'] = True
    if args.base_replan:
        result['base_replan'] = True
    if args.plan_only:
        return result

    stock_sequence = core.run_observed_sequence

    def with_material(model, data, launches, **kwargs):
        _, actual = material_profile(model, material)
        if actual != profile:
            raise ValueError('Actual model differs from the preflight material calibration')
        if args.wind_estimate:
            from controllers.wind_track import WindTrack
            kwargs['integration_sensor'] = WindTrack
        kwargs['integration_audit'] = args.integration_audit
        if args.wind_profile != 'calm':
            from experiments.wind_profiles import wind_for
            winds = {}
            def wind_hook(m, state, info, index, start, p, v, target):
                if index not in winds:
                    horizontal_speed = float(np.linalg.norm(np.asarray(v)[:2]))
                    duration = float(np.linalg.norm((np.asarray(target)-np.asarray(p))[:2]) / horizontal_speed)
                    # wind_for is specified for flight times above 0.3 s. For short
                    # frontal throws use its lower supported normalization time.
                    winds[index] = wind_for(args.wind_profile, args.seed, index, max(.300001, duration))
                body = m.body('projectile')
                state.xfrc_applied[body.id, :3] = float(body.mass[0]) * winds[index].at(float(state.time)-start)
            kwargs['integration_wind'] = wind_hook
        run = stock_sequence(model, data, launches, **kwargs)
        if model_sha256(model) != profile['configured_model_sha256']:
            raise ValueError('A rollout changed the compiled contact material')
        return run

    runnable = tape[:len(world)]
    if not runnable:
        run = dict(rows=[], cadence_failure=None, initial_state_sha256=None)
    else:
        hand = mobile.PlanGatedPreshape if args.policy == 'stock' else VideoHand
        if args.predictive_contact:
            from controllers.blind_hand import blind
            hand = blind(hand)
        original_prepare = mobile.prepare_sequence
        def prepare_integration():
            from functools import partial
            from experiments.mobile_base_integration import LoggedBase, RequestBase, GuardedRequestBase, LockedBase
            model, data, options, planner = original_prepare()
            if args.base_request or args.base_locked or args.integration_audit:
                base_type = (GuardedRequestBase if args.base_deadline_guard else RequestBase) if args.base_request else LockedBase if args.base_locked else LoggedBase
                base = base_type(model, options['intercept_origin'])
                options = dict(options, base_controller=base)
                planner = partial(planner.func, *planner.args, **dict(planner.keywords, base=base))
            if args.base_replan:
                from experiments.mobile_replan_base import ReplanBase
                native = options['base_controller']
                base = ReplanBase(model, options['intercept_origin'])
                for name in ('arm_feedforward', 'checked_handover'):
                    if hasattr(native, name):
                        setattr(base, name, getattr(native, name))
                options = dict(options, base_controller=base)
                planner = partial(planner.func, *planner.args, **dict(planner.keywords, base=base))
            return model, data, options, planner
        from experiments.mobile_base_integration import WindMobileMPC
        planner_class = WindMobileMPC if args.wind_estimate else mobile.PlanGatedMPC
        original_release_options = mobile.release_options
        def release_integration(*call_args, **call_kwargs):
            options = original_release_options(*call_args, **call_kwargs)
            if args.integration_audit:
                options['record_solver_times'] = True
            if args.predictive_contact:
                options.update(contact_detection_delay=.020, post_contact_object='predictive')
            return options
        with patch.object(core, 'run_observed_sequence', with_material), patch.object(mobile, 'PlanGatedPreshape', hand), \
             patch.object(mobile, 'prepare_sequence', prepare_integration), patch.object(mobile, 'PlanGatedMPC', planner_class), \
             patch.object(mobile, 'release_options', release_integration):
            run = mobile.run_policy(args.seed, runnable, 'plan_gated')
    run['unlaunched'] = [dict(shot=i+1, scheduled_s=i*core.PERIOD_S, reason='physical_cadence_stopped' if run['cadence_failure']
                              else 'insufficient_floor_clearance' if i == len(world) else 'launcher_stopped_after_unsafe_slot')
                         for i in range(len(run['rows']), len(tape))]
    result.update(score=single_score(run['rows'], args.shots, continuous=True), **run)
    return result


def dual_trial(args):
    from dataclasses import asdict
    from experiments import anonymous_two_cart as dual
    from experiments.anonymous_two_cart_validation import CAMERA_PROFILES, frozen_episode

    if args.family == 'burst':
        episode = dual.make_episode(args.seed, (0., 0., -9.81), .002, blocks=1 if args.blocks is None else args.blocks)
    else:
        if args.blocks is not None:
            raise ValueError('--blocks can be used with the burst family')
        episode = frozen_episode(args.seed, args.family.replace('-', '_'))
    result = dict(platform='dual', seed=args.seed, policy=args.policy, family=args.family,
                  camera=args.camera, scheduled=len(episode.launches), duration_s=episode.duration_s,
                  launchers=[asdict(launch) for launch in episode.launches])
    if args.plan_only:
        return result
    trial = dual.run_closed_loop(episode, camera_profile=CAMERA_PROFILES[args.camera],
                                 recover_missed_camera_frame=args.policy == 'anonymous-continuity')
    bound = [x for x in trial['identity_audit'] if x['result'] == 'matched']
    q = sum(int(x['qualified']) for x in bound)
    if q != trial['identity_confirmed_qualified']:
        raise ValueError('Qualified duplicate or unconfirmed source credit')
    count = len(episode.launches)
    score = dict(scheduled=count, launched=count, observed_tracks=trial['forecast_tracks'], assigned_tracks=trial['assigned_tracks'],
                 identity_confirmed_bindings=len(bound), held=sum(int(x['held']) for x in bound), qualified=q,
                 qualified_per_minute=trial['identity_confirmed_qualified_per_minute'])
    result.update(score=score, trial=trial)
    return result


def shape_trial(args):
    from experiments import applied_plan_lead_closure as lead
    from experiments import round_object_catch, shape_catch
    from experiments.intercept_tracking import initial
    from experiments.observed_long_arc import capture_center, throws
    from scene_setup.round_objects import build_round_scene
    from scene_setup.scene import build_scene

    if args.trace_dir is not None and args.object != 'box':
        raise ValueError('Timeline recording is currently available only for box trials')
    mode = args.policy or config()['shape']['policies'][args.object]
    paired_can = mode in ('visual115', 'tactile-stock')
    if paired_can and args.object != 'can':
        raise ValueError('The visual115 policy and its tactile-stock comparator have can-only confirmation')
    profile = args.profile or config()['shape']['profiles'][args.object]
    model = build_scene('box') if args.object == 'box' else build_round_scene(args.object)
    material = lead.configure_material(model, 'glove20') if paired_can else None
    state = initial(model)
    center = capture_center(state)
    palm = state.body('hand/palm_lower').xmat.reshape(3, 3).copy()
    cases = {item[0]: item for item in throws(center, model.opt.gravity, args.seed)}
    if len(set(args.cases)) != len(args.cases) or any(case not in cases for case in args.cases):
        raise ValueError(f'Use distinct native cases from {sorted(cases)}')
    fixtures, rows = [], []
    for case in args.cases:
        _, p, v, duration, *_ = cases[case]
        attitude = fixture = None
        if paired_can:
            fixture = lead.fixture_for(model, args.object, args.seed, case)
            p, v, quat, omega, _ = fixture
        elif args.object == 'box':
            quat, omega = shape_catch.box_launch(args.seed, case)
        else:
            attitude = round_object_catch.launch_attitude(args.seed, case, duration, palm)
            _, _, quat, omega = attitude
        fixtures.append(dict(case=case, position_m=p.tolist(), velocity_m_s=v.tolist(),
                             quaternion_wxyz=quat.tolist(), angular_velocity_rad_s=omega.tolist()))
        if args.plan_only:
            continue
        first = {}
        audit = None
        if args.trace_dir is not None:
            from box_timeline import BoxTimeline
            audit = BoxTimeline(model, args.seed, case, args.trace_dir)

        def observe(_, data, info, observer, tracker):
            if audit is not None:
                audit.record(model, data, info)
            if not first and observer.estimate is not None:
                last_capture = float(observer.frames[-1][0])
                forecast_s = float(observer.estimate.time)
                if last_capture + observer.latency_s > forecast_s + EPS:
                    raise ValueError('Object fit used a measurement before delivery')
                first.update(forecast_s=forecast_s, first_observed_s=float(observer.frames[0][0]),
                             last_observed_s=last_capture, latency_s=observer.latency_s)

        if paired_can:
            compare = lead.compare

            def trace_compare(*args, record_frame, **kwargs):
                def both(*values):
                    record_frame(*values)
                    observe(*values)

                return compare(*args, record_frame=both, **kwargs)

            branch = 'lead115' if mode == 'visual115' else 'stock'
            with patch.object(lead, 'compare', trace_compare):
                row = lead.run_throw(model, args.object, args.seed, case, fixture, branch, profile, 'visual')
            if lead.material_signature(model) != material['signature']:
                raise ValueError('A rollout changed the evaluated glove material')
            rows.append(dict(row, camera=first or None))
        elif args.object == 'box':
            if audit is None:
                row = shape_catch.simulate(model, args.seed, case, p, v, profile, mode,
                                           grasp='original', record_frame=observe)
            else:
                from experiments import contact_preview
                original_run = contact_preview.run_case

                def traced_run(*call_args, **call_kwargs):
                    previous = call_kwargs.get('step_observer')

                    def both(*values):
                        if previous is not None:
                            previous(*values)
                        audit.record_motion(*values)

                    call_kwargs['step_observer'] = both
                    return original_run(*call_args, **call_kwargs)

                with patch.object(contact_preview, 'run_case', traced_run):
                    row = shape_catch.simulate(model, args.seed, case, p, v, profile, mode,
                                               grasp='original', record_frame=observe)
                audit.save()
            rows.append(dict(row, camera=first or None))
        else:
            rows.append(round_object_catch.simulate(model, args.object, args.seed, case, (p, v), attitude, mode,
                                                    profile=profile))
    return dict(platform='shape', object=args.object, seed=args.seed, policy=mode, profile=profile,
                scheduled=len(fixtures), launchers=fixtures, material=material, **({} if args.plan_only else dict(
                    score=single_score(rows, len(fixtures), continuous=False, is_shape=True), rows=rows)))


def doctor(imports_only):
    import importlib

    import mujoco
    import numpy as np
    import osqp
    from scipy import sparse
    from scene_setup.mobile_scene import build_mobile_scene
    from scene_setup.round_objects import build_round_scene
    from scene_setup.scene import build_scene
    from scene_setup.two_cart_scene import build_two_cart_scene

    dependencies = {name: metadata.version(name) for name in ('numpy', 'scipy', 'mujoco', 'osqp')}
    if not hasattr(osqp, '__version__'):
        raise RuntimeError('Install the public OSQP package listed in requirements.txt')
    for name in ('experiments.fixed_ready_yaw', 'experiments.mobile_plan_gated_confirmation',
                 'experiments.mobile_tactile_material_capture', 'experiments.anonymous_two_cart',
                 'experiments.anonymous_two_cart_validation', 'experiments.shape_catch',
                 'experiments.round_object_catch', 'experiments.applied_plan_lead_closure'):
        module = importlib.import_module(name)
        if not Path(module.__file__).resolve().is_relative_to(ROOT):
            raise RuntimeError(f'{name} resolved outside this source archive')
    result = dict(python=sys.version.split()[0], dependencies=dependencies, installed_mujoco=mujoco.__version__,
                  installed_osqp=osqp.__version__, physics_steps=0)
    if imports_only:
        return result
    models = dict(fixed=build_scene('ball', previous_ball=True), mobile=build_mobile_scene(previous_ball=True),
                  dual=build_two_cart_scene(2, 3), box=build_scene('box'), can=build_round_scene('can'),
                  capsule=build_round_scene('capsule'))
    result['models'] = {name: dict(qpos=model.nq, dofs=model.nv, actuators=model.nu, step_s=model.opt.timestep)
                        for name, model in models.items()}
    solver = osqp.OSQP()
    solver.setup(P=sparse.eye(1, format='csc'), q=np.array([-1.]), A=sparse.eye(1, format='csc'),
                 l=np.array([0.]), u=np.array([2.]), verbose=False)
    solution = solver.solve(raise_error=True)
    if abs(float(solution.x[0]) - 1.) > 1.e-3:
        raise RuntimeError('OSQP failed the one-dimensional smoke QP')
    result['solver_check'] = solution.info.status
    return result


def main(argv=None):
    defaults = config()
    parser = parser_for(defaults)
    args = parser.parse_args(argv)
    if args.command == 'doctor':
        print(json.dumps(doctor(args.imports_only), indent=2, allow_nan=False))
        return
    from controllers import timing
    timing.set_mode(getattr(args, 'timing', 'measured'))
    runner = {'fixed': fixed_trial, 'mobile': mobile_trial, 'dual': dual_trial, 'shape': shape_trial}[args.command]
    from controllers.catching_mpc import CatchingMPC
    from controllers.sphere_cage import SphereCageClosure
    from controllers.deadline_arm_filter import DeadlineArmFilter
    if getattr(args, 'profile_times', False) and args.timing != 'fixed':
        raise ValueError('--profile-times requires --timing fixed; instrumentation changes measured deadlines')
    profile_rows = []
    def timed(original, label):
        @wraps(original)
        def wrapped(*args, **kwargs):
            cpu, wall = time.process_time_ns(), time.perf_counter_ns()
            try:
                return original(*args, **kwargs)
            finally:
                profile_rows.append(dict(component=label, cpu_ms=(time.process_time_ns()-cpu)/1.e6,
                                         wall_ms=(time.perf_counter_ns()-wall)/1.e6))
        return wrapped
    # Legacy per-shot diagnostics stay visible on stderr; stdout is valid JSON.
    with ExitStack() as stack:
        stack.enter_context(redirect_stdout(sys.stderr))
        stack.enter_context(patch.object(CatchingMPC, 'fast_demo', getattr(args, 'fast_demo', False)))
        stack.enter_context(patch.object(SphereCageClosure, 'fast_demo', getattr(args, 'fast_demo', False)))
        if getattr(args, 'profile_times', False):
            for cls, name, label in ((CatchingMPC, 'solve', 'mpc'),
                                     (DeadlineArmFilter, 'command', 'arm_filter'),
                                     (SphereCageClosure, 'command', 'hand')):
                stack.enter_context(patch.object(cls, name, timed(getattr(cls, name), label)))
        if args.command in ('fixed', 'mobile'):
            from controllers.catching_mpc import CatchingMPC

            with patch.object(CatchingMPC, 'default_terminal_screen', args.terminal_screen):
                result = runner(args)
        else:
            result = runner(args)
    if getattr(args, 'profile_times', False):
        result['compute_profile'] = profile_rows
    document = json.dumps(result, indent=2, allow_nan=False, default=json_scalar) + '\n'
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(document, encoding='utf-8')
        print(json.dumps({k: result[k] for k in ('platform', 'policy', 'seed', 'terminal_screen', 'scheduled', 'score') if k in result},
                         indent=2, allow_nan=False))
    else:
        print(document, end='')


if __name__ == '__main__':
    main()
