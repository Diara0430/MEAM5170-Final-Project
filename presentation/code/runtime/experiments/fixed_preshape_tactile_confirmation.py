"""Pair the validated fixed-arm preshape with shadow and active tactile admission."""

import argparse
import contextlib
import io
import json
from pathlib import Path

from controllers.catch_approach import CatchApproach
from controllers.lock_timing import TimingMPC
from controllers.observed_tactile_fallback import ObservedTactileFallback
from experiments.continuous_front_catch import CadenceViolation, home_data, run_observed_sequence
from experiments.fast_retention_catch import PRESHAPE_RAD
from experiments.fixed_tactile_fallback_validation import POLICIES, SPEED_SCALES, admission_summary, verify_admissions
from experiments.front_catch import FRONT, PLANES_M, POSTURES
from experiments.learned_velocity_match import ROOT
from experiments.level_observed_catch import launch_conditions
from experiments.mobile_plan_gated_preshape import digest, native_state
from experiments.observed_long_arc import capture_center
from experiments.single_arm_paired_validation import EPS, PERIODS, FixedFastPreshape, audit, fresh_tape, summarize
from scene_setup.scene import build_scene


SEEDS = tuple(range(13721, 13733))
PERIOD_S = PERIODS['fixed']
RELEASE_S = 1.55


class PreshapeTouchTrace(FixedFastPreshape):
    def __init__(self, model, hand, *, observe):
        super().__init__(model, hand, observe=observe)
        self.first_touch_angles = None

    def observe(self, model, data, velocity=None):
        super().observe(model, data, velocity=velocity)
        if self.first_touch_angles is None:
            self.first_touch_angles = data.qpos[self.qadr[:3]].tolist()


def run_policy(seed, tape, enabled, *, experimental_hand=None, planner_type=TimingMPC,
               ready_posture=None, release_reset_type=None):
    model = build_scene('ball', previous_ball=True)
    data = home_data(model, POSTURES[30])
    center = capture_center(data).copy()
    if ready_posture is not None:
        data = home_data(model, ready_posture)
    initial_state = digest(native_state(model, data))
    hands, planners = [], []

    def hand_factory(model, hand):
        if experimental_hand is None:
            grasp = PreshapeTouchTrace(model, hand, observe=lambda: planners[-1].observer.estimate if planners else None)
        else:
            shot = len(hands)
            grasp = experimental_hand(model, hand, lambda: planners[shot] if shot < len(planners) else None)
        hands.append(grasp)
        return grasp

    def planner_factory(*args, **kwargs):
        planner = planner_type(*args, **kwargs)
        planners.append(planner)
        return planner

    options = dict(horizontal_approach=FRONT, intercept_origin=center, heights=PLANES_M,
                   approach=CatchApproach(fraction=.30), hand_controller_factory=hand_factory,
                   observed_tactile_fallback=ObservedTactileFallback(enabled))
    if release_reset_type is not None:
        options['release_reset'] = release_reset_type(model, POSTURES[30] if ready_posture is None else ready_posture)
    launches = [launch_conditions(model, center, spec) for _, spec in tape]
    failure = None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            rows = run_observed_sequence(model, data, launches, trial_options=options,
                release_after=RELEASE_S, planner_type=planner_factory, seed=seed, period=PERIOD_S,
                carry_previous_ball=True)['results']
    except CadenceViolation as error:
        rows, failure = error.completed, str(error)
    audit('fixed', rows, period=PERIOD_S)
    verify_admissions(rows, enabled)
    if len(rows) != len(tape) and failure is None:
        raise ValueError('The fixed policy silently lost scheduled launches')
    for index, (row, grasp) in enumerate(zip(rows, hands, strict=True)):
        if row['shot'] != index + 1 or abs(row['release_s'] - row['launch_s'] - RELEASE_S) > EPS:
            raise ValueError('A fixed trial changed the inherited launch or release cadence')
        if (row['contact_s'] is None) != (grasp.first_touch_angles is None):
            raise ValueError('First-touch hand telemetry and the physical contact event disagree')
        row.update(fast_preshape_observed_speed_m_s=grasp.preshape_decision_speed,
                   fast_preshape_angle_rad=grasp.config.preshape_angle,
                   middle_joint_rad_at_first_touch=grasp.first_touch_angles)
        if experimental_hand is not None:
            row['closure_decision'] = grasp.decision_summary()
    return dict(rows=rows, cadence_failure=failure, initial_state_sha256=initial_state)


def attribution(episodes):
    result = dict(first_actual_activations=[], exact_activations=[], qualified_before_first=dict(shadow=0, tactile=0),
                  strong_angle_activations=0)
    for episode in episodes:
        shadow, active = [episode[policy]['rows'] for policy in POLICIES]
        initial = next((index for index, row in enumerate(active)
                        if (row['tactile_fallback'] or {}).get('applied')), None)
        stop = len(episode['launcher']) if initial is None else initial
        for policy, rows in zip(POLICIES, (shadow, active), strict=True):
            result['qualified_before_first'][policy] += sum(row['qualified'] for row in rows[:stop])
        for index, row in enumerate(active):
            applied = row['tactile_fallback']
            if not applied or not applied['applied']:
                continue
            older = shadow[index] if index < len(shadow) else None
            old_gate = older['tactile_fallback'] if older is not None else None
            exact = bool(old_gate and old_gate['eligible']
                         and old_gate['pre_gate_state_sha256'] == applied['pre_gate_state_sha256']
                         and old_gate['delivered_track_sha256'] == applied['delivered_track_sha256']
                         and abs(old_gate['decision_s'] - applied['decision_s']) <= EPS)
            event = dict(seed=episode['seed'], shot=index + 1, first_in_tape=index == initial,
                         exact_pre_gate=exact, held=bool(row['held']), qualified=bool(row['qualified']),
                         shadow_qualified=bool(older and older['qualified']),
                         observed_speed_m_s=row['fast_preshape_observed_speed_m_s'],
                         preshape_angle_rad=row['fast_preshape_angle_rad'])
            result['strong_angle_activations'] += row['fast_preshape_angle_rad'] == PRESHAPE_RAD
            if index == initial:
                result['first_actual_activations'].append(event)
            if exact:
                result['exact_activations'].append(event)
    return result


def validate(output, limit):
    settings = dict(seeds=list(SEEDS), speed_scales=list(SPEED_SCALES), cadence_s=PERIOD_S,
                    release_after_s=RELEASE_S, prior_projectile_retained=True, strong_angle_rad=PRESHAPE_RAD,
                    strong_speed_gate=FixedFastPreshape.minimum_speed_m_s,
                    contact_distance_m=ObservedTactileFallback.maximum_distance_m,
                    minimum_inward_speed_m_s=ObservedTactileFallback.minimum_inward_speed_m_s,
                    min_delivered_frames=ObservedTactileFallback.minimum_frames)
    report = json.loads(output.read_text(encoding='utf-8')) if output.exists() else dict(settings=settings, episodes=[])
    episodes = report['episodes']
    start = len(episodes)
    if report['settings'] != settings or [episode['seed'] for episode in episodes] != list(SEEDS[:start]):
        raise ValueError('Checkpoint does not match this fixed preshape and tactile study')
    stop = len(SEEDS) if limit is None else min(start + limit, len(SEEDS))
    for index in range(start, stop):
        seed = SEEDS[index]
        tape, groups = fresh_tape('fixed', seed, fixed_family='front',
                                  front_speed_scale=SPEED_SCALES[index % len(SPEED_SCALES)])
        order = POLICIES if index % 2 == 0 else POLICIES[::-1]
        episode = dict(seed=seed, launcher=tape, groups=groups, run_order=order, period_s=PERIOD_S)
        for policy in order:
            episode[policy] = run_policy(seed, tape, policy == 'tactile')
        if episode['shadow']['initial_state_sha256'] != episode['tactile']['initial_state_sha256']:
            raise ValueError('Both fixed policies must start in the same native state')
        episodes.append(episode)
        report.update(**summarize(episodes, 'tactile', 'fixed', baseline='shadow'), complete=len(episodes) == len(SEEDS),
                      admissions=admission_summary(episodes), attribution=attribution(episodes))
        staging = output.with_suffix(output.suffix + '.tmp')
        staging.write_text(json.dumps(report, allow_nan=False), encoding='utf-8')
        staging.replace(output)
        print(seed, {policy: (len(episode[policy]['rows']), sum(row['qualified'] for row in episode[policy]['rows']))
                     for policy in POLICIES}, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'fixed_preshape_tactile_confirmation.json')
    parser.add_argument('--episodes-this-run', type=int)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    if args.episodes_this_run is not None and args.episodes_this_run < 1:
        parser.error('--episodes-this-run must be positive')
    if args.plan_only:
        for index, seed in enumerate(SEEDS):
            scale = SPEED_SCALES[index % len(SPEED_SCALES)]
            tape, _ = fresh_tape('fixed', seed, fixed_family='front', front_speed_scale=scale)
            print(seed, scale, [round(float(spec[2]), 3) for _, spec in tape])
        return
    validate(args.output, args.episodes_this_run)


if __name__ == '__main__':
    main()
