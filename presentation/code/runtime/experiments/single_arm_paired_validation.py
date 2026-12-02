"""Pair observed single-arm controllers on fresh fixed and mobile catch tapes."""

import argparse
import contextlib
from dataclasses import replace
from functools import partial
import io
import json
import os
from pathlib import Path

import numpy as np

from controllers.catch_approach import CatchApproach, FeasiblePalmAlignment
from controllers.lock_timing import TimingMPC
from controllers.release_reset import ReleaseReset
from controllers.sphere_cage import SphereCageClosure
from experiments.continuous_front_catch import CadenceViolation, home_data, run_observed_sequence
from experiments.fast_retention_catch import FastPreshape, MobileCaptureTrace, PRESHAPE_RAD
from experiments.front_catch import FRONT, PLANES_M, POSTURES
from experiments.learned_velocity_match import ROOT
from experiments.level_observed_catch import SHOTS as FRONT_SHOTS
from experiments.level_observed_catch import launch_conditions as front_launch
from experiments.mixed_mobile_observed_catch import MixedCatchMPC, prepare_sequence, short_launch
from experiments.observed_long_arc import capture_center
from experiments.single_arm_mobile_release import ADAPTIVE_POLICIES, RELEASE_DELAYS_S, ReleaseTrace
from experiments.speed_range_catch import ROUTE, SPEED_GROUPS, schedule, varied_front
from experiments.two_cart_arm_continuity import ArmContinuitySelector
from experiments.wide_observed_catch import HEIGHT_OFFSETS, READY_POSTURE, SHOTS, WideCatchMPC
from experiments.wide_observed_catch import launch_conditions, lower_palm_for_release
from scene_setup.scene import build_scene


FIXED_ARC_SEEDS = tuple(range(13201, 13209))
FIXED_FRONT_SEEDS = tuple(range(13209, 13217))
DEFAULT_SEEDS = {'fixed': tuple(seed for pair in zip(FIXED_ARC_SEEDS, FIXED_FRONT_SEEDS, strict=True)
                                for seed in pair), 'mobile': tuple(range(13301, 13311))}
PERIODS = {'fixed': 3., 'mobile': 2.5}
FIXED_FRONT_SPEED_SCALES = (.85, 1., 1.20, 1.45)
CANDIDATES = ('tilt', 'continuity', 'tilt_continuity', 'guarded_alignment', 'fixed_preshape',
              'fixed_fast_preshape', 'fixed_front_wrist_slack', *RELEASE_DELAYS_S)
CAMERA_LATENCY_S = .020
EPS = 1.e-8


class ContinuityPlanner:
    """Keep the inherited feasible-QP shortlist and record what reaches the tracker."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.continuity = ArmContinuitySelector()
        self.applied_alternates = 0

    def solve(self, data, p, v, now, previous, durations=None):
        base = getattr(self, 'base', None)
        self.contact_selector = None if base is not None and base.mode == 'front' else self.continuity
        self.continuity.active_reference = previous
        self.continuity.proposed = None
        plan, info = super().solve(data, p, v, now, previous, durations=durations)
        if plan is not None and plan is self.continuity.proposed:
            plan.single_arm_continuity_alternate = True
        return plan, info

    def on_applied(self, plan, now):
        super().on_applied(plan, now)
        self.applied_alternates += int(getattr(plan, 'single_arm_continuity_alternate', False))


class FixedContinuityMPC(ContinuityPlanner, WideCatchMPC):
    pass


class MobileContinuityMPC(ContinuityPlanner, MixedCatchMPC):
    pass


class FrontContinuityMPC(ContinuityPlanner, TimingMPC):
    pass


class FrontWristSlackMPC(TimingMPC):
    """Isolate the orientation bound used in the upstream rolling reach study."""

    def __init__(self, *args, **kwargs):
        kwargs['orientation_tolerance'] = .085
        super().__init__(*args, **kwargs)


class FixedPreshape(SphereCageClosure):
    """Shorten finger travel using the fixed arm's existing closure."""

    def __init__(self, model, hand):
        super().__init__(model, hand)
        self.config = replace(self.config, preshape_angle=.38)


class FixedFastPreshape(SphereCageClosure):
    """Use the faster grasp on a fixed front approach when the observed speed warrants it."""

    minimum_speed_m_s = 1.55

    def __init__(self, model, hand, *, observe):
        super().__init__(model, hand)
        self.observe_trajectory = observe
        self.preshape_decision_speed = None

    def prepare(self, model, data, now, nominal):
        if self.preshape_decision_speed is None and now >= nominal - self.config.preshape_lead:
            estimate = self.observe_trajectory()
            if estimate is not None:
                velocity = estimate.at(nominal)[1]
                self.preshape_decision_speed = float(np.linalg.norm(velocity[:2]))
                if self.preshape_decision_speed >= self.minimum_speed_m_s:
                    self.config = replace(self.config, preshape_angle=PRESHAPE_RAD)
        super().prepare(model, data, now, nominal)


def fresh_tape(platform, seed, maximum=None, *, fixed_family=None, front_speed_scale=1.):
    front_tape = fixed_family == 'front' or (fixed_family is None and seed in FIXED_FRONT_SEEDS)
    if platform == 'fixed' and front_tape:
        bounds = np.array([3., .002, .035, .03, .004, .007])
        rng = np.random.default_rng(seed)
        shots = np.asarray(FRONT_SHOTS) + rng.uniform(-bounds, bounds, size=(len(FRONT_SHOTS), len(bounds)))
        shots[:, 1] = np.rint(shots[:, 1] / .002) * .002
        shots[:, 2] *= front_speed_scale
        tape = [('fixed_front', tuple(shot)) for shot in shots]
        groups = ['fixed_front'] * len(tape)
    elif platform == 'fixed':
        rng = np.random.default_rng(seed)
        tape = []
        for heading, distance, height, duration, offset in SHOTS:
            delta = rng.uniform(-1., 1., 7) * [4., .025, .018, .008, .009, .011, .009]
            tape.append(('arc', (heading + delta[0], distance + delta[1], height + delta[2],
                                 .002 * round((duration + delta[3]) / .002),
                                 tuple(np.asarray(offset) + delta[4:]))))
        groups = ['arc'] * len(tape)
    else:
        profile_index = (seed - DEFAULT_SEEDS['mobile'][0]) % 8
        tape, tags = schedule(seed, profile_index)
        # The speed-range study used a fixed warm-up. Give it a fresh launcher
        # seed so every scheduled ball serves as a scored pair here.
        warmup_index = len(ROUTE) - 1
        warmup = tape[warmup_index][1]
        rng = np.random.default_rng(np.random.SeedSequence([seed, 133]))
        tape[warmup_index] = varied_front(warmup, warmup[2] + rng.uniform(-.018, .018), False, rng)
        groups = [tag[1] if tag is not None else ('arc' if kind == 'arc' else 'front_warmup')
                  for (kind, _), tag in zip(tape, tags, strict=True)]
    return tape[:maximum], groups[:maximum]


def run_policy(platform, seed, tape, policy, *, output_name=None, record_release=False,
               fixed_keep_previous=False, period=None, observed_tactile_fallback=None,
               mobile_preshape_gate=None):
    period = PERIODS[platform] if period is None else period
    continuity_enabled = policy in ('continuity', 'tilt_continuity')
    fixed_front = tape[0][0] == 'fixed_front'
    if observed_tactile_fallback is not None and (platform != 'fixed' or not fixed_front or policy != 'base'):
        raise ValueError('This tactile fallback comparison requires fixed front catches with the stock controller')
    if policy == 'fixed_front_wrist_slack' and (platform != 'fixed' or not fixed_front):
        raise ValueError('Wrist orientation slack requires the fixed front launch family')
    if mobile_preshape_gate is not None and platform != 'mobile':
        raise ValueError('The mobile preshape transfer requires a cart')
    if fixed_front:
        model = build_scene('ball', previous_ball=fixed_keep_previous)
        data = home_data(model, POSTURES[30])
        center = capture_center(data).copy()
        make_planner = FrontContinuityMPC if continuity_enabled else TimingMPC
        if policy == 'fixed_front_wrist_slack':
            make_planner = FrontWristSlackMPC
        options = dict(horizontal_approach=FRONT, intercept_origin=center, heights=PLANES_M,
                       approach=CatchApproach(fraction=.30))
        release_after, previous_ball = 1.55, fixed_keep_previous
    elif platform == 'fixed':
        model = build_scene('ball', previous_ball=fixed_keep_previous)
        data = home_data(model, READY_POSTURE)
        center = capture_center(data).copy()
        rotation = data.body('hand/palm_lower').xmat.reshape(3, 3).copy()
        solver = FixedContinuityMPC if continuity_enabled else WideCatchMPC
        make_planner = partial(solver, capture_rotation=rotation)
        options = dict(heights=HEIGHT_OFFSETS, intercept_origin=center,
                       approach=CatchApproach(fraction=.14), release_motion=lower_palm_for_release)
        release_after, previous_ball = 1.78, fixed_keep_previous
    else:
        model, data, options, make_planner = prepare_sequence()
        center = options['intercept_origin']
        if continuity_enabled:
            make_planner = partial(MobileContinuityMPC, **make_planner.keywords)
        options.update(hand_controller_factory=partial(FastPreshape, base=options['base_controller']),
                       release_reset=ReleaseReset(model, READY_POSTURE))
        release_after, previous_ball = 1.88, True
    if policy in ('tilt', 'tilt_continuity'):
        options['approach'] = replace(options['approach'], tilt=True)
    if policy == 'guarded_alignment':
        original = options['approach']
        options['approach'] = FeasiblePalmAlignment(fraction=original.fraction,
                                                    nonlinear=original.nonlinear, entry=original.entry)
    if policy == 'fixed_preshape':
        if platform != 'fixed':
            raise ValueError('The fixed preshape policy requires a fixed arm')
        options['hand_controller_factory'] = FixedPreshape
    if observed_tactile_fallback is not None:
        options['observed_tactile_fallback'] = observed_tactile_fallback
    release_trace = None
    if platform == 'mobile' and (record_release or policy in RELEASE_DELAYS_S):
        release_trace = ReleaseTrace(model, options['base_controller'], shadow=policy.endswith('_shadow'),
                                     period=period, adaptive=policy in ADAPTIVE_POLICIES)
        options['pre_step_observer'] = release_trace.sample
        options['arm_acceleration_observer'] = release_trace.measure_acceleration
        if policy in RELEASE_DELAYS_S:
            options['early_release_motion'] = (RELEASE_DELAYS_S[policy], release_trace.attempt)

    launchers = {'fixed_front': partial(front_launch, model, center), 'short': partial(short_launch, model),
                 'arc': partial(launch_conditions, model, center)}
    launch_states = [launchers[kind](shot) for kind, shot in tape]
    planners = []
    fast_grasps = []
    traced_grasps = []

    if mobile_preshape_gate is not None:
        def traced_hand(model, hand):
            grasp = MobileCaptureTrace(model, hand, base=options['base_controller'], speed_gate=mobile_preshape_gate)
            traced_grasps.append(grasp)
            return grasp

        options['hand_controller_factory'] = traced_hand

    if policy == 'fixed_fast_preshape':
        if not fixed_front:
            raise ValueError('The fixed fast preshape policy requires front approaches')

        def fast_hand(model, hand):
            grasp = FixedFastPreshape(model, hand, observe=lambda: planners[-1].observer.estimate if planners else None)
            fast_grasps.append(grasp)
            return grasp

        options['hand_controller_factory'] = fast_hand

    def record_planner(*args, **kwargs):
        planner = make_planner(*args, **kwargs)
        planners.append(planner)
        return planner

    failure = None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            result = run_observed_sequence(model, data, launch_states, trial_options=options,
                                           release_after=release_after, output_name=output_name,
                                           planner_type=record_planner, seed=seed,
                                           period=period, carry_previous_ball=previous_ball)
        rows = result['results']
    except CadenceViolation as error:
        rows, failure = error.completed, str(error)
    for row, planner in zip(rows, planners, strict=True):
        continuity = getattr(planner, 'continuity', None)
        if continuity is not None:
            row.update(continuity_comparisons=continuity.comparisons,
                       continuity_deadline_skips=continuity.deadline_skips,
                       continuity_applied_alternates=planner.applied_alternates)
    if release_trace is not None:
        release_trace.annotate(rows)
    if fast_grasps:
        for row, grasp in zip(rows, fast_grasps, strict=True):
            row.update(fast_preshape_observed_speed_m_s=grasp.preshape_decision_speed,
                       fast_preshape_angle_rad=grasp.config.preshape_angle)
    if traced_grasps:
        for row, grasp in zip(rows, traced_grasps, strict=True):
            row['contact_capture_trace'] = grasp.summary()
    audit(platform, rows, period=period)
    return dict(rows=rows, cadence_failure=failure)


def audit(platform, rows, *, period=None):
    period = PERIODS[platform] if period is None else period
    for index, row in enumerate(rows):
        launch, forecast, plan = (row[key] for key in ('launch_s', 'forecast_s', 'plan_s'))
        if abs(launch - index * period) > EPS:
            raise ValueError('A trial broke its assigned launcher cadence')
        if forecast is not None and (row['first_prediction_frames'] != 4 or
                row['first_observation_s'] < launch - EPS or
                row['last_observation_s'] + CAMERA_LATENCY_S > forecast + EPS):
            raise ValueError('A trial used a camera frame before delivery')
        for motion in (plan, row.get('base_move_s')):
            if motion is not None and (forecast is None or motion < forecast - EPS):
                raise ValueError('A trial commanded interception before its forecast')
        expected = (row['held'] and row['peak_accel'] <= 4. and row['peak_speed'] <= 1. and
                    row['force_fraction'] <= 1.000001 and row['margin'] >= 0.)
        if bool(row['qualified']) != bool(expected):
            raise ValueError('Seven-axis qualification disagrees with the measured limits')


def summarize(episodes, candidate, platform, *, baseline='base'):
    policies = (baseline, candidate)
    labels = sorted({group for episode in episodes for group in episode['groups']})

    def counts(entries):
        rows = [row for row in entries if row is not None]
        return dict(scheduled=len(entries), launched=len(rows),
                    observed=sum(row['forecast_s'] is not None for row in rows),
                    touched=sum(row['contact_s'] is not None for row in rows),
                    held=sum(row['held'] for row in rows), qualified=sum(row['qualified'] for row in rows),
                    qp_overruns=sum(row['qp_overruns'] for row in rows),
                    arm_deadline_misses=sum(row['arm_deadline_misses'] or 0 for row in rows),
                    continuity_applied_alternates=sum(row.get('continuity_applied_alternates', 0) for row in rows))

    all_pairs = []
    episode_delta = []
    duration = []
    for episode in episodes:
        scheduled = len(episode['groups'])
        padded = []
        for policy in policies:
            rows = episode[policy]['rows']
            padded.append(rows + [None] * (scheduled - len(rows)))
        pairs = list(zip(episode['groups'], *padded, episode['launcher'], strict=True))
        all_pairs.extend(pairs)
        episode_delta.append(sum(int(bool(rhs and rhs['qualified'])) - int(bool(lhs and lhs['qualified']))
                                 for _, lhs, rhs, _ in pairs))
        duration.append(episode.get('period_s', PERIODS[platform]) * scheduled)

    total = sum(duration)
    results = {}
    for i, policy in enumerate(policies, 1):
        result = counts([pair[i] for pair in all_pairs])
        result.update(qualified_per_minute=60. * result['qualified'] / total,
                      cadence_failures=sum(episode[policy]['cadence_failure'] is not None for episode in episodes),
                      by_launcher_group={label: counts([pair[i] for pair in all_pairs if pair[0] == label])
                                         for label in labels},
                      by_measured_incoming_direction={direction: counts([
                          pair[i] for pair in all_pairs if pair[i] is not None
                          and pair[i].get('incoming_direction') == direction])
                          for direction in ('horizontal', 'rising', 'descending')},
                      by_launcher_bearing={label: counts([pair[i] for pair in all_pairs
                                                         if bearing(pair[3][1][0]) == label])
                                           for label in ('front', 'side', 'rear')})
        if platform == 'mobile':
            result['by_frontal_speed_band_m_s'] = [dict(speed_range=[low, high], **counts([
                pair[i] for pair in all_pairs if pair[0] in ('horizontal', 'rising')
                and low <= pair[3][1][2] <= high])) for low, high in SPEED_GROUPS]
        results[policy] = result
    gains = sum(bool(rhs and rhs['qualified']) and not bool(lhs and lhs['qualified']) for _, lhs, rhs, _ in all_pairs)
    losses = sum(bool(lhs and lhs['qualified']) and not bool(rhs and rhs['qualified']) for _, lhs, rhs, _ in all_pairs)
    draws = np.random.default_rng(7127).integers(len(episodes), size=(10000, len(episodes)))
    simulated = 60. * np.asarray(episode_delta)[draws].sum(axis=1) / np.asarray(duration)[draws].sum(axis=1)
    return dict(duration_s=total, policies=results, paired=dict(qualified_gains=gains, qualified_losses=losses,
                delta_qualified_per_minute=60. * (gains - losses) / total,
                episode_bootstrap_95_per_minute=np.quantile(simulated, [.025, .975]).tolist()))


def bearing(heading):
    heading = abs((heading + 180.) % 360. - 180.)
    if heading <= 45.:
        return 'front'
    return 'rear' if heading >= 135. else 'side'


def validate(platform, candidate, seeds, maximum, output, *, fixed_family=None, episodes_this_run=None,
             fixed_keep_previous=False, front_speed_spread=False, front_speed_scales=None):
    settings = dict(platform=platform, candidate=candidate, seeds=list(seeds), maximum=maximum)
    if fixed_family is not None:
        settings['fixed_family'] = fixed_family
    if fixed_keep_previous:
        settings['fixed_keep_previous'] = True
    speed_scales = FIXED_FRONT_SPEED_SCALES if front_speed_spread else front_speed_scales
    if speed_scales is not None:
        settings['fixed_front_speed_scales'] = list(speed_scales)
    episodes = []
    if output.exists():
        previous = json.loads(output.read_text(encoding='utf-8'))
        if previous['settings'] != settings:
            raise ValueError('An existing report uses different experiment settings')
        episodes = previous['episodes']
        if [episode['seed'] for episode in episodes] != list(seeds[:len(episodes)]):
            raise ValueError('Checkpoint does not match the requested seed order')
    stop = len(seeds) if episodes_this_run is None else min(len(seeds), len(episodes) + episodes_this_run)
    for i in range(len(episodes), stop):
        seed = seeds[i]
        speed_scale = speed_scales[i % len(speed_scales)] if speed_scales is not None else 1.
        tape, groups = fresh_tape(platform, seed, maximum, fixed_family=fixed_family, front_speed_scale=speed_scale)
        order = ('base', candidate) if seed % 2 else (candidate, 'base')
        episode = dict(seed=seed, groups=groups, launcher=tape, run_order=order)
        for policy in order:
            episode[policy] = run_policy(platform, seed, tape, policy, record_release=candidate in RELEASE_DELAYS_S,
                                         fixed_keep_previous=fixed_keep_previous)
            rows = episode[policy]['rows']
            print(f'{platform} {seed} {policy}: {len(rows)}/{len(tape)} launched, '
                  f'{sum(row["held"] for row in rows)} held, {sum(row["qualified"] for row in rows)} qualified', flush=True)
        episodes.append(episode)
        report = dict(settings=settings, episodes=episodes, **summarize(episodes, candidate, platform))
        staging = output.with_name(f'{output.name}.{os.getpid()}.tmp')
        staging.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        staging.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('platform', choices=tuple(PERIODS))
    parser.add_argument('--candidate', choices=CANDIDATES, default='tilt')
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--max-shots', type=int)
    parser.add_argument('--fixed-family', choices=('arc', 'front'), help='override the fixed seed-to-family split')
    parser.add_argument('--fixed-keep-previous', action='store_true', help='retain the detached previous ball in physics')
    speeds = parser.add_mutually_exclusive_group()
    speeds.add_argument('--front-speed-spread', action='store_true', help='cycle through four fixed front speed scales')
    speeds.add_argument('--front-speed-scales', nargs='+', type=float, help='cycle through supplied front speed scales')
    parser.add_argument('--episodes-this-run', type=int, help='add only this many complete pairs to the report')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    seeds = tuple(args.seeds or DEFAULT_SEEDS[args.platform])
    if min(seeds) < 0 or len(set(seeds)) != len(seeds):
        parser.error('Seeds must be unique and nonnegative')
    if args.max_shots is not None and args.max_shots < 1:
        parser.error('--max-shots must be positive')
    if args.fixed_family is not None and args.platform != 'fixed':
        parser.error('--fixed-family requires the fixed platform')
    if args.fixed_keep_previous and args.platform != 'fixed':
        parser.error('--fixed-keep-previous requires the fixed platform')
    if (args.front_speed_spread or args.front_speed_scales is not None) and (
            args.platform != 'fixed' or args.fixed_family != 'front'):
        parser.error('Front speed scales require the fixed front launch family')
    if args.front_speed_scales is not None and any(not np.isfinite(x) or x <= 0. for x in args.front_speed_scales):
        parser.error('Front speed scales must be positive and finite')
    if args.candidate in RELEASE_DELAYS_S and args.platform != 'mobile':
        parser.error('Release cadence candidates require the mobile platform')
    if args.candidate == 'fixed_preshape' and args.platform != 'fixed':
        parser.error('fixed_preshape requires the fixed platform')
    if args.candidate in ('fixed_fast_preshape', 'fixed_front_wrist_slack') and (
            args.platform != 'fixed' or args.fixed_family != 'front'):
        parser.error(f'{args.candidate} requires the fixed front launch family')
    if args.episodes_this_run is not None and args.episodes_this_run < 1:
        parser.error('--episodes-this-run must be positive')
    output = args.output or ROOT / f'single_arm_{args.platform}_{args.candidate}_validation.json'
    validate(args.platform, args.candidate, seeds, args.max_shots, output,
             fixed_family=args.fixed_family, episodes_this_run=args.episodes_this_run,
             fixed_keep_previous=args.fixed_keep_previous, front_speed_spread=args.front_speed_spread,
             front_speed_scales=args.front_speed_scales)


if __name__ == '__main__':
    main()
