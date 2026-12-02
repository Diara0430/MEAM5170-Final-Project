"""Pair a universal 12-degree ready yaw with the original raised fixed arm at 2.5 s/ball."""

import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from controllers.intercept_planner import InterceptPlanner
from experiments import fixed_heading_ready as ready
from experiments import fixed_preshape_tactile_confirmation as fixed
from experiments.continuous_front_catch import home_data
from experiments.fixed_heading_generalization import plan
from experiments.observed_long_arc import capture_center
from experiments.single_arm_evidence_audit import cluster_interval, rows_pair, scores
from experiments.tactile_sphere_center import TactileSphereMixin


MODES = ('raised', 'yaw12')
PERIOD = 2.5
COHORTS = {'development': range(19501, 19509), 'confirmation': range(19541, 19557)}


def calibrate():
    model, setup = ready.calibration()
    q = np.array(setup['ready_q_rad']['raised_ready'])
    state = home_data(model, q)
    center = capture_center(state).copy()
    checker = InterceptPlanner(model, state)
    matrix = state.body(checker.palm).xmat.reshape(3, 3).copy()
    a = np.deg2rad(12.)
    spin = np.array([[np.cos(a), -np.sin(a), 0.], [np.sin(a), np.cos(a), 0.], [0., 0., 1.]])
    target, _, _ = checker.solve_pose(center, spin @ matrix)
    if target is None:
        raise ValueError('Ready yaw IK failed')
    target = np.round(target, 9)
    probe = home_data(model, target)
    actual = probe.body(checker.palm).xmat.reshape(3, 3)
    rotation_error = np.degrees(np.arccos(np.clip((np.trace(actual @ (spin @ matrix).T) - 1.) / 2., -1., 1.)))
    displacement = float(np.linalg.norm(capture_center(probe) - center))
    path, speed, accel, margin = checker.trajectory(target, .95)
    if displacement > .0005 or rotation_error > .25 or speed > .90 or accel > 2.8 or margin < 0. or checker.path_collision(path):
        raise ValueError('Universal ready yaw exceeds its calibration tolerance')
    return model, dict(setup, q_by_mode={'raised': q.tolist(), 'yaw12': target.tolist()},
                       yaw_center_motion_m=displacement, yaw_pose_error_deg=float(rotation_error),
                       neutral_to_yaw_speed_rad_s=float(speed), neutral_to_yaw_accel_rad_s2=float(accel))


class YawHand(TactileSphereMixin, fixed.PreshapeTouchTrace):
    def __init__(self, model, hand, planner):
        super().__init__(model, hand, observe=lambda: planner().observer.estimate if planner() is not None else None)
        self.onset_s = self.first_opposed_s = None
        self.first_loaded_groups = None

    def observe(self, model, data, velocity=None):
        super().observe(model, data, velocity)
        stamp = float(data.time - model.opt.timestep)
        if self.onset_s is None:
            self.onset_s = stamp
            self.first_loaded_groups = sorted(int(g) for g in self.support.loaded)
        if self.first_opposed_s is None and self.support.holding:
            self.first_opposed_s = stamp

    def decision_summary(self):
        return dict(super().decision_summary(), first_loaded_groups=self.first_loaded_groups,
                    first_opposed_after_touch_s=None if self.first_opposed_s is None else self.first_opposed_s-self.onset_s)


def layout(seeds):
    fixtures = []
    for i in range(len(seeds)):
        fixture = plan(i, seeds=seeds)
        fixture['order'] = list(MODES if (i + i//4) % 2 == 0 else MODES[::-1])
        fixtures.append(fixture)
    return json.loads(json.dumps(fixtures))


def run_tape(fixture, mode, setup, world, guard):
    tape = fixture['launcher'][:len(world)]
    if tape:
        with patch.object(fixed, 'PERIOD_S', PERIOD):
            trial = fixed.run_policy(fixture['seed'], tape, True, experimental_hand=YawHand,
                                     ready_posture=setup['q_by_mode'][mode],
                                     release_reset_type=ready.FixedHeadingReleaseReset)
    else:
        trial = dict(rows=[], cadence_failure=None, initial_state_sha256=None)
    with patch.object(ready, 'PERIOD_S', PERIOD):
        ready.record_unlaunched(trial, fixture['launcher'], guard)
    for i, row in enumerate(trial['rows']):
        actual = (row['launch'], row['designed_point'], row['inbound_at_plane'])
        if actual != tuple(world[i]) or abs(row['launch_s'] - i*PERIOD) > 1.e-8:
            raise ValueError('The ready intervention altered an actual world throw or cadence')
        if i == 0 and not np.allclose(row['arm_q_at_launch'], setup['q_by_mode'][mode], rtol=0., atol=1.e-9):
            raise ValueError('First shot did not start in the requested posture')
        if row['qualified'] != bool(row['held'] and row['peak_speed']<=1. and row['peak_accel']<=4.
                                    and row['margin']>=0. and row['force_fraction']<=1.000001):
            raise ValueError('Seven-axis qualification reconstruction failed')
    return trial


def summarize(episodes):
    result = {}
    for side in ('all', 'positive', 'negative'):
        blocks = []
        for ep in episodes:
            pairs = rows_pair(*(ep[m]['rows'] for m in MODES), len(ep['launcher']))
            blocks.append([p for p, (_, spec) in zip(pairs,ep['launcher'],strict=True)
                           if side == 'all' or (spec[0] > 0) == (side == 'positive')])
        pairs = [pair for block in blocks for pair in block]
        combined = scores(pairs)
        for name in ('held','qualified'):
            def difference(block):
                return 100*sum(int(bool(b and b[name]))-int(bool(a and a[name])) for a,b in block)
            combined[name]['tape_bootstrap_95_pp'] = cluster_interval(blocks, difference, len)
        for j, mode in enumerate(MODES):
            rows = [p[j] for p in pairs if p[j] is not None]
            counters = Counter(launched=len(rows), planned=sum(r['plan_s'] is not None for r in rows),
                touched=sum(r['contact_s'] is not None for r in rows), closed=sum(r['close_s'] is not None for r in rows),
                opposed_by_150ms=sum((d:=r['closure_decision']['first_opposed_after_touch_s']) is not None and d<=.15000001 for r in rows),
                held=sum(r['held'] for r in rows), qualified=sum(r['qualified'] for r in rows))
            combined[mode] = dict(counters)
        result[side] = dict(scheduled=len(pairs), **combined)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', choices=COHORTS, required=True)
    parser.add_argument('--episodes-this-run', type=int)
    args = parser.parse_args()
    model, setup = calibrate()
    fixtures = layout(COHORTS[args.cohort])
    path = Path(ready.ROOT) / f'fixed_ready_yaw_{args.cohort}.json'
    config = dict(calibration=setup, fixtures=fixtures, period_s=PERIOD,
                  dose='Constant world +12 deg yaw about the raised capture center, including release reset. No information about next launch.')
    output = ready.read_checkpoint(path) if path.exists() or path.with_suffix('.tmp').exists() else dict(settings=config, episodes=[], complete=False)
    if output['settings'] != config:
        raise ValueError('Incompatible frozen ready-yaw checkpoint')
    done = output['episodes']
    n = len(done) - int(bool(done and not all(m in done[-1] for m in MODES)))
    limit = len(fixtures) if args.episodes_this_run is None else min(len(fixtures), n+args.episodes_this_run)
    for i in range(n,limit):
        fixture = fixtures[i]
        if i == len(done):
            done.append(dict(fixture))
        ep = done[i]
        world, guard = ready.launcher_prefix(model,setup,fixture['launcher'])
        for mode in fixture['order']:
            if mode in ep:
                continue
            ep[mode] = run_tape(fixture,mode,setup,world,guard)
            complete = [e for e in done if all(m in e for m in MODES)]
            if complete:
                output['summary'] = summarize(complete)
            output['complete'] = len(complete)==len(fixtures)
            ready.write_checkpoint(path,output)
            print(fixture['seed'], mode, len(ep[mode]['rows']), flush=True)


if __name__ == '__main__':
    main()
