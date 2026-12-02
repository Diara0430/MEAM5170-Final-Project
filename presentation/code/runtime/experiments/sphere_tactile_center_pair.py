"""Pair stock post-contact geometry with a tactile sphere-center estimate on new continuous throws."""

import argparse
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import fixed_heading_ready as ready
from experiments import fixed_preshape_tactile_confirmation as fixed
from experiments import mobile_plan_gated_confirmation as mobile
from experiments.single_arm_evidence_audit import cluster_interval, rows_pair, scores
from experiments.single_arm_pad_numeric_live import layout, manifest_sha256


MODES = ('stock_geometry', 'tactile_center')
SEEDS = {'fixed': tuple(range(18601, 18609)), 'mobile': tuple(range(18621, 18629))}
RUNS = Path(__file__).resolve().parents[1] / 'runs'


def run_branch(platform, fixture, mode, calibration, tactile_mixin):
    host, field = (fixed, 'PreshapeTouchTrace') if platform == 'fixed' else (mobile, 'PlanGatedPreshape')
    original = getattr(host, field)
    controller = type('TactileGeometryClosure', (tactile_mixin, original), {}) if mode == MODES[1] else original
    hands = []

    class RecordedHand(controller):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.first_touch_hash = None
            self.estimate_squared_errors = []
            hands.append(self)

        def observe(self, model, data, velocity=None):
            if self.first_touch_hash is None:
                # Post-step diagnostic on both arms of the pair, outside the controller input path.
                state = np.concatenate(([data.time], data.qpos, data.qvel, data.ctrl, data.qacc_warmstart))
                self.first_touch_hash = sha256(state.tobytes()).hexdigest()
            super().observe(model, data, velocity=velocity)
            if mode == MODES[1] and self.support.estimate is not None:
                # Scoring only, after the causal observer returned. Use both the solver's
                # contact geometry and the integrated position available at the next command.
                center = self.support.estimate.center_m
                solver_error = center - data.geom_xpos[self.support.projectile]
                integrated_error = center - data.joint('flight').qpos[:3]
                self.estimate_squared_errors.append((solver_error @ solver_error, integrated_error @ integrated_error))

    tape = fixture['launcher']
    with patch.object(host, field, RecordedHand):
        if platform == 'fixed':
            model, setup = calibration
            world, guard = ready.launcher_prefix(model, setup, tape)
            if world:
                result = fixed.run_policy(fixture['seed'], tape[:len(world)], True,
                    ready_posture=setup['ready_q_rad']['raised_ready'], release_reset_type=ready.FixedHeadingReleaseReset)
                ready.annotate(result, 'raised_ready', setup, world)
            else:
                result = dict(rows=[], cadence_failure=None, initial_state_sha256=None)
            ready.record_unlaunched(result, tape, guard)
        else:
            result = mobile.run_policy(fixture['seed'], tape, 'plan_gated')
    for row, grasp in zip(result['rows'], hands, strict=True):
        if (row['contact_s'] is None) != (grasp.first_touch_hash is None):
            raise ValueError('Recorded contact hook and native touch event differ')
        row['hand_geometry'] = dict(first_touch_fingerprint=grasp.first_touch_hash,
            ik_attempts=sum(r['plan_called'] for r in grasp.rows),
            ik_failures=sum(r['plan_failed'] for r in grasp.rows),
            ik_overruns=sum(r['plan_overrun'] for r in grasp.rows))
        if mode == MODES[1]:
            telemetry = grasp.decision_summary()
            if len(grasp.estimate_squared_errors) != telemetry['valid_contact_centers']:
                raise ValueError('The audit lost a valid tactile center observation')
            rmse = np.sqrt(np.mean(grasp.estimate_squared_errors, axis=0)) if grasp.estimate_squared_errors else (None, None)
            telemetry.update(solver_pose_rmse_m=rmse[0], next_command_pose_rmse_m=rmse[1])
            row['hand_geometry']['tactile_estimator'] = telemetry
    return result


def summary(episodes):
    blocks = [rows_pair(*(ep[m]['rows'] for m in MODES), len(ep['launcher'])) for ep in episodes]
    pairs = [pair for block in blocks for pair in block]
    outcome = scores(pairs)
    for key in ('held', 'qualified'):
        def difference(block):
            return sum(100. * (int(bool(b and b[key])) - int(bool(a and a[key]))) for a, b in block)
        outcome[key]['sequence_bootstrap_95_pp'] = cluster_interval(blocks, difference, len)
    same = [(a,b) for a,b in pairs if a and b and a['hand_geometry']['first_touch_fingerprint'] is not None
            and a['hand_geometry']['first_touch_fingerprint'] == b['hand_geometry']['first_touch_fingerprint']]
    return dict(scheduled=len(pairs), **outcome, matching_first_touch_count=len(same),
                matching_first_touch_scores=scores(same) if same else None)


def main():
    from experiments.tactile_sphere_center import TactileSphereMixin
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('platform', choices=SEEDS)
    parser.add_argument('--episodes-this-run', type=int)
    args = parser.parse_args()
    if args.episodes_this_run is not None and args.episodes_this_run < 1:
        parser.error('--episodes-this-run must be positive')
    fixtures = layout(args.platform, SEEDS[args.platform], MODES)
    path = RUNS / f'sphere_tactile_center_pair_{args.platform}.json'
    settings = dict(platform=args.platform, modes=list(MODES), seeds=list(SEEDS[args.platform]),
                    launcher_sha256=manifest_sha256(fixtures), input='Completed-step tactile contact position, '
                    'oriented normal and load, known sphere radius, and robot state after first touch.')
    report = ready.read_checkpoint(path) if path.exists() or path.with_suffix('.tmp').exists() else dict(
        settings=settings, episodes=[], complete=False)
    if report['settings'] != settings:
        raise ValueError('The source experiment differs from this frozen comparison')
    calibration = ready.calibration() if args.platform == 'fixed' else None
    completed_this_run = 0
    for i, fixture in enumerate(fixtures):
        if i == len(report['episodes']):
            report['episodes'].append(fixture.copy())
        ep = report['episodes'][i]
        if any(ep[k] != v for k, v in fixture.items()):
            raise ValueError('A scheduled launcher or policy order changed')
        if all(m in ep for m in MODES):
            continue
        for m in fixture['order']:
            if m in ep:
                continue
            ep[m] = run_branch(args.platform, fixture, m, calibration, TactileSphereMixin)
            if all(m in ep for m in MODES) and ep[MODES[0]]['initial_state_sha256'] != ep[MODES[1]]['initial_state_sha256']:
                raise ValueError('The paired policies started from different physical states')
            done = [record for record in report['episodes'] if all(policy in record for policy in MODES)]
            report['complete'] = len(done) == len(fixtures)
            report['summary'] = summary(done) if done else None
            ready.write_checkpoint(path, report)
        completed_this_run += 1
        print(fixture['seed'], report['summary'], flush=True)
        if completed_this_run == args.episodes_this_run:
            break


if __name__ == '__main__':
    main()
