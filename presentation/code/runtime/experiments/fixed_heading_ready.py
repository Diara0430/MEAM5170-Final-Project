"""Compare two universal fixed-arm ready postures on frozen wide-angle launches."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

import mujoco
import numpy as np

from controllers.intercept_planner import InterceptPlanner
from controllers.release_reset import ReleaseReset
from experiments.continuous_front_catch import home_data
from experiments.fixed_grasp_factorial import counts
from experiments.fixed_heading_generalization import ANGLE_BANDS, angle_band, plan
from experiments.fixed_preshape_tactile_confirmation import PERIOD_S, PreshapeTouchTrace, run_policy
from experiments.front_catch import POSTURES
from experiments.learned_velocity_match import ROOT
from experiments.level_observed_catch import UnsafeFrontLaunch, launch_conditions
from experiments.observed_long_arc import capture_center
from experiments.single_arm_evidence_audit import cluster_interval, rows_pair, scores
from experiments.single_arm_paired_validation import EPS
from scene_setup.scene import build_scene


BASE = 'both'
CANDIDATES = ('original_ready', 'raised_ready')
DEVELOPMENT = tuple(range(16801, 16809))
CONFIRMATION = tuple(range(16821, 16837))
REPLICATION = tuple(range(16881, 16897))
COHORTS = dict(development=DEVELOPMENT, confirmation=CONFIRMATION, replication=REPLICATION)
DEVELOPMENT_REPORT = ROOT / 'fixed_heading_ready_development.json'
RAISE_M = .035
READY_ERROR_RAD = .020
READY_SPEED_RAD_S = .020
BANDS = tuple(f'{lo}-{hi}' for lo, hi in ANGLE_BANDS)


class FixedHeadingReleaseReset(ReleaseReset):
    allows_fixed_base = True

    def __init__(self, model, ready_q):
        self.dofs = [model.joint(f'joint{i}').dofadr[0] for i in range(1, 8)]
        super().__init__(model, ready_q)

    def begin(self):
        super().begin()
        self.sequence_end = None

    @staticmethod
    def admits_hand(hand):
        return isinstance(hand, PreshapeTouchTrace)

    def update(self, data, checker, now, release_at, sequence_end, touching, *, tip_reference=None):
        if self.sequence_end is None:
            self.sequence_end = sequence_end
        return super().update(data, checker, now, release_at, sequence_end, touching,
                              tip_reference=tip_reference)

    def sample(self, data):
        super().sample(data)
        if self.sequence_end is not None and data.time >= self.sequence_end - EPS:
            self.readings.update(ready_interval_end_error_rad=self.error(data.qpos[self.qadr]),
                ready_interval_end_speed_rad_s=float(np.max(np.abs(data.qvel[self.dofs]))))


def calibration():
    model = build_scene('ball', previous_ball=True)
    state = home_data(model, POSTURES[30])
    center = capture_center(state).copy()
    checker = InterceptPlanner(model, state)
    rotation = state.body(checker.palm).xmat.reshape(3, 3).copy()
    raised, _, _ = checker.solve_pose(center + [0., 0., RAISE_M], rotation)
    if raised is None:
        raise ValueError('The frozen raised ready pose failed inverse kinematics')
    raised = np.round(raised, 9)
    path, speed, acceleration, margin = checker.trajectory(raised, .95)
    if speed > .90 or acceleration > 2.8 or margin < 0. or checker.path_collision(path):
        raise ValueError('The fixed ready calibration violates the original release bounds')
    raised_state = home_data(model, raised)
    actual_shift = capture_center(raised_state) - center
    actual_rotation = raised_state.body(checker.palm).xmat.reshape(3, 3)
    orientation = np.degrees(np.arccos(np.clip((np.trace(actual_rotation @ rotation.T) - 1.) / 2., -1., 1.)))
    if np.linalg.norm(actual_shift - [0., 0., RAISE_M]) > .002 or orientation > 1.:
        raise ValueError('The raised ready calibration exceeds its position or orientation budget')
    return model, dict(world_launcher_origin_m=center.tolist(), raise_requested_m=RAISE_M,
        realized_ready_shift_m=actual_shift.tolist(), realized_ready_rotation_deg=float(orientation),
        ready_q_rad={'original_ready': list(POSTURES[30]), 'raised_ready': raised.tolist()},
        calibration_path=dict(max_speed_rad_s=float(speed), max_acceleration_rad_s2=float(acceleration),
                              minimum_joint_margin_rad=float(margin)))


def frozen_layout(seeds, policies):
    orders = tuple(permutations(policies))
    if len(policies) == 3:
        order_cycle = [orders[i] for i in (0, 3, 4, 5, 2, 1)]
    else:
        order_cycle = orders
    layout = []
    for i in range(len(seeds)):
        tape = plan(i, seeds=seeds)
        position = i if len(policies) == 3 else i + tape['block']
        tape['order'] = list(order_cycle[position % len(order_cycle)])
        layout.append(tape)
    return layout


def launcher_world(model, setup, tape):
    origin = np.asarray(setup['world_launcher_origin_m'])
    return [(position.tolist(), target.tolist(), incoming.tolist())
            for _, position, _, target, incoming in
            (launch_conditions(model, origin, spec) for _, spec in tape)]


def launcher_prefix(model, setup, tape):
    origin = np.asarray(setup['world_launcher_origin_m'])
    world = []
    for i, (_, spec) in enumerate(tape):
        try:
            _, position, _, target, incoming = launch_conditions(model, origin, spec)
        except UnsafeFrontLaunch as error:
            return world, dict(shot=i + 1, scheduled_s=i * PERIOD_S, reason='insufficient_floor_clearance',
                               initial_height_m=error.height_m, required_height_m=error.minimum_m)
        world.append((position.tolist(), target.tolist(), incoming.tolist()))
    return world, None


def record_unlaunched(trial, tape, guard):
    records = []
    for i in range(len(trial['rows']), len(tape)):
        if trial['cadence_failure'] is not None:
            reason = 'physical_cadence_stopped'
        elif i + 1 == guard['shot']:
            reason = guard['reason']
        else:
            reason = 'launcher_stopped_after_unsafe_slot'
        records.append(dict(shot=i + 1, scheduled_s=i * PERIOD_S, reason=reason))
    trial['unlaunched'] = records


def reset_status(row):
    start = row.get('reset_start_s')
    error = row.get('ready_interval_end_error_rad')
    speed = row.get('ready_interval_end_speed_rad_s')
    settled = error is not None and speed is not None and error <= READY_ERROR_RAD and speed <= READY_SPEED_RAD_S
    if start is None:
        return 'within_tolerance_without_reset' if settled else 'no_reference'
    if row.get('reset_end_error_rad') is None:
        return 'reference_did_not_finish'
    return 'settled' if settled else 'finished_outside_tolerance'


def annotate(trial, policy, setup, world, *, reset_enabled=None):
    if reset_enabled is None:
        reset_enabled = policy != BASE
    goal = np.asarray(setup['ready_q_rad']['raised_ready' if policy == 'raised_ready' else 'original_ready'])
    rows = trial['rows']
    for i, row in enumerate(rows):
        launch, aimed, inbound = world[i]
        if (row['launch'] != launch or row['designed_point'] != aimed or row['inbound_at_plane'] != inbound):
            raise ValueError('Changing ready posture moved the frozen world launcher')
        error = float(np.max(np.abs(np.asarray(row['arm_q_at_launch']) - goal)))
        if i == 0 and error > EPS:
            raise ValueError('First launch did not begin from the explicitly configured ready pose')
        status = reset_status(row) if reset_enabled else 'disabled'
        if row.get('reset_start_s') is not None:
            if not reset_enabled or not (row['release_s'] + .28 - EPS <= row['reset_start_s']
                    < row['reset_end_s'] <= row['launch_s'] + PERIOD_S - .08 + EPS):
                raise ValueError('Ready reset ran outside the completed shot release interval')
        row['ready_trace'] = dict(launch_pose_source='initial_configuration' if i == 0 else 'continuous_state',
            launch_error_rad=error, launch_in_tolerance=error <= READY_ERROR_RAD and
            row['arm_peak_speed_at_launch_rad_s'] <= READY_SPEED_RAD_S,
            previous_reset_status=rows[i-1]['ready_trace']['outgoing_reset_status'] if i else None,
            outgoing_reset_status=status)


def compare(episodes, candidate, *, bands=BANDS, slot=None):
    blocks = []
    for ep in episodes:
        aligned = rows_pair(ep['trials'][BASE]['rows'], ep['trials'][candidate]['rows'], len(ep['launcher']))
        indices = [i for i, (_, spec) in enumerate(ep['launcher'])
                   if angle_band(spec[0]) in bands and (slot is None or (i == 0) == (slot == 'first'))]
        if indices:
            blocks.append([aligned[i] for i in indices])
    pairs = [pair for block in blocks for pair in block]
    comparison = scores(pairs)
    comparison['scheduled'] = len(pairs)
    for j, name in enumerate((BASE, candidate)):
        launched = [pair[j] for pair in pairs if pair[j] is not None]
        comparison[name] = dict(counts(launched, len(pairs)),
            qp_overruns=sum(row['qp_overruns'] for row in launched),
            arm_deadline_misses=sum(row['arm_deadline_misses'] or 0 for row in launched),
            outgoing_resets=dict(Counter(row['ready_trace']['outgoing_reset_status'] for row in launched)),
            incoming_after_settled_reset=sum(row['ready_trace']['previous_reset_status'] == 'settled'
                                             and row['ready_trace']['launch_in_tolerance'] for row in launched))
    for outcome in ('held', 'qualified'):
        def difference(block):
            return sum(int(bool(new and new[outcome])) - int(bool(old and old[outcome])) for old, new in block)

        comparison[outcome].update(net=difference(pairs),
            episode_bootstrap_95_pp=cluster_interval(blocks, lambda b: 100. * difference(b), len))
    return comparison


def summarize(episodes, policies, *, development, complete):
    results = {}
    eligible = []
    for candidate in policies[1:]:
        total = compare(episodes, candidate)
        bands = {band: compare(episodes, candidate, bands=(band,)) for band in BANDS}
        low_mid_change = sum(bands[b]['qualified']['net'] for b in BANDS[:-1])
        wide_change = bands[BANDS[-1]]['qualified']['net']
        overall_change = total['qualified']['net']
        qualifies = overall_change > 0 and wide_change > 0 and low_mid_change >= 0
        results[candidate] = dict(total=total, by_absolute_heading_deg=bands,
            first_launch=compare(episodes, candidate, slot='first'),
            subsequent_launches=compare(episodes, candidate, slot='subsequent'),
            passes_development_screen=qualifies if development else None)
        if qualifies:
            eligible.append((overall_change, wide_change, -CANDIDATES.index(candidate), candidate))
    choice = max(eligible)[3] if development and complete and eligible else None
    return dict(contrasts=results, selected_confirmation_policy=choice)


def read_checkpoint(path):
    staged = path.with_suffix('.tmp')
    if staged.exists():
        try:
            return json.loads(staged.read_text(encoding='utf-8'))
        except json.JSONDecodeError:
            # If staging itself was interrupted, the published checkpoint is still intact.
            if not path.exists():
                raise
    return json.loads(path.read_text(encoding='utf-8'))


def write_checkpoint(path, report):
    payload = json.dumps(report, allow_nan=False) + '\n'
    staged = path.with_suffix('.tmp')
    staged.write_text(payload, encoding='utf-8')
    try:
        staged.replace(path)
    except PermissionError:
        # The host can disallow overwriting by rename. Leave the staged copy available during the write.
        path.write_text(payload, encoding='utf-8')
        try:
            staged.unlink()
        except PermissionError:
            pass


def validate(output, cohort, limit, development_report):
    development = cohort == 'development'
    seeds = COHORTS[cohort]
    if development:
        policies = (BASE, *CANDIDATES)
    else:
        result = read_checkpoint(development_report)
        choice = result.get('summary', {}).get('selected_confirmation_policy')
        if (not result['complete'] or result['settings']['seeds'] != list(DEVELOPMENT)
                or result['settings']['cohort'] != 'development' or choice not in CANDIDATES):
            raise ValueError('Independent evaluation requires a candidate selected by the complete development screen')
        policies = (BASE, choice)
    model, setup = calibration()
    layout = frozen_layout(seeds, policies)
    settings = dict(cohort=cohort, seeds=list(seeds), policies=list(policies), setup=setup,
        cadence_s=PERIOD_S, readiness_tolerances=[READY_ERROR_RAD, READY_SPEED_RAD_S],
        development_rule='Positive net Q overall and at 35–45 degrees, without net Q loss below 35 degrees; '
                         'rank by overall Q, then wide-angle Q, then prefer the original height.',
        layout_sha256=sha256(json.dumps(layout, separators=(',', ':')).encode()).hexdigest())
    if output.exists() or output.with_suffix('.tmp').exists():
        report = read_checkpoint(output)
    else:
        report = dict(settings=settings, episodes=[])
    episodes = report['episodes']
    if report['settings'] != settings or len(episodes) > len(layout):
        raise ValueError('This checkpoint does not use the frozen readiness experiment')
    for saved, expected in zip(episodes, layout[:len(episodes)], strict=True):
        if any(saved[k] != v for k, v in expected.items()):
            raise ValueError('A frozen launcher tape or run order changed')
    start = len(episodes) - bool(episodes and len(episodes[-1]['trials']) < len(policies))
    stop = len(layout) if limit is None else min(len(layout), start + limit)
    for i in range(start, stop):
        if i == len(episodes):
            episodes.append(dict(layout[i], trials={}))
        episode = episodes[i]
        tape, trials = episode['launcher'], episode['trials']
        world, guard = launcher_prefix(model, setup, tape)
        if guard is not None:
            episode['launcher_floor_guard'] = guard
        runnable = tape[:len(world)]
        for policy in episode['order']:
            if policy in trials:
                continue
            if runnable:
                trial = run_policy(episode['seed'], runnable, True,
                    ready_posture=setup['ready_q_rad']['raised_ready'] if policy == 'raised_ready' else None,
                    release_reset_type=None if policy == BASE else FixedHeadingReleaseReset)
            else:
                trial = dict(rows=[], cadence_failure=None, initial_state_sha256=None)
            annotate(trial, policy, setup, world)
            if guard is not None:
                record_unlaunched(trial, tape, guard)
            trials[policy] = trial
            if BASE in trials and 'original_ready' in trials and (
                    trials[BASE]['initial_state_sha256'] != trials['original_ready']['initial_state_sha256']):
                raise ValueError('The original-height reset altered the first launch state')
            complete_episodes = [ep for ep in episodes if len(ep['trials']) == len(policies)]
            report['complete'] = len(complete_episodes) == len(layout)
            if complete_episodes:
                report['summary'] = summarize(complete_episodes, policies, development=development,
                                              complete=report['complete'])
            write_checkpoint(output, report)
            print(episode['seed'], policy, len(trial['rows']), sum(r['held'] for r in trial['rows']),
                  sum(r['qualified'] for r in trial['rows']), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', choices=tuple(COHORTS), default='development')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--development-report', type=Path, default=DEVELOPMENT_REPORT)
    parser.add_argument('--episodes-this-run', type=int)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    if args.episodes_this_run is not None and args.episodes_this_run < 1:
        parser.error('--episodes-this-run must be positive')
    if args.plan_only:
        _, setup = calibration()
        if args.cohort == 'development':
            layout = frozen_layout(DEVELOPMENT, (BASE, *CANDIDATES))
        else:
            seeds = COHORTS[args.cohort]
            layout = [plan(i, seeds=seeds) for i in range(len(seeds))]
        print(json.dumps(dict(calibration=setup, launcher_tapes=layout), indent=2))
    else:
        validate(args.output or ROOT / f'fixed_heading_ready_{args.cohort}.json',
                 args.cohort, args.episodes_this_run, args.development_report)
