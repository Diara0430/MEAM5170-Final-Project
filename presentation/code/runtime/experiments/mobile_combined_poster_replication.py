"""Evaluate tracking and finger stiffness on the same native three-condition mobile tapes."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import osqp

from experiments import single_arm_nominal_tracker as nominal
from experiments import single_arm_nominal_tracker_factorial as factorial
from experiments import single_arm_pad_numeric_live as pad
from experiments.mobile_preshape_transfer import confirmation_tape
from experiments.single_arm_evidence_audit import cluster_interval, scores


SEEDS = tuple(range(23201, 23219))
CELLS = {
    'pd_full20': ('pd_gravity', 'full20'),
    'id_full20': ('inverse', 'full20'),
    'id_k75': ('inverse', 'finger_k75'),
}
MODES = tuple(CELLS)
CONTRASTS = {
    'tracking_only': MODES[:2],
    'material_on_inverse': MODES[1:],
    'combined_vs_original': (MODES[0], MODES[-1]),
}
PERIOD_S = pad.PERIODS['mobile']
EPS = 1.e-8
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'runs' / 'mobile_combined_poster_replication.json'


def orders():
    cycles = tuple(tuple(MODES[(i + j) % 3] for j in range(3)) for i in range(3))
    reversed_cycles = tuple(row[::-1] for row in cycles)
    result = []
    for offset in range(0, len(SEEDS), 6):
        rng = np.random.default_rng(np.random.SeedSequence([SEEDS[offset], 517]))
        groups = [cycles, reversed_cycles]
        if offset // 6 % 2:
            groups.reverse()
        rows = [[options[i] for i in rng.permutation(3)] for options in groups]
        result.extend(list(row) for pair in zip(*rows, strict=True) for row in pair)
    if Counter(map(tuple, result)) != {row: 3 for row in permutations(MODES)}:
        raise ValueError('Six treatment permutations must each appear three times')
    for parity in (0, 1):
        for position in range(len(MODES)):
            if Counter(row[position] for row in result[parity::2]) != {mode: 3 for mode in MODES}:
                raise ValueError('A condition was favored by launcher parity and run position')
    return result


def fixture_plan():
    fixtures = []
    for seed, order in zip(SEEDS, orders(), strict=True):
        tape, groups = confirmation_tape(seed)
        if len(tape) != 13 or len(groups) != 13:
            raise ValueError('Each independent tape must contain thirteen scheduled balls')
        fixtures.append(dict(seed=seed, launcher=tape, groups=groups, order=order))
    model, _, options, _ = pad.mobile.prepare_sequence()
    material_fixtures = [dict(fixture, order=[CELLS[mode][1] for mode in fixture['order'] if mode != MODES[0]])
                         for fixture in fixtures]
    check = pad.replication_preflight('mobile', material_fixtures, None)
    for fixture in fixtures:
        launches = [factorial.short_launch(model, spec) if kind == 'short'
                    else factorial.launch_conditions(model, options['intercept_origin'], spec)
                    for kind, spec in fixture['launcher']]
        world = pad.physical_launches(launches)
        fixture.update(launches=world, world_launches_sha256=pad.manifest_sha256(world))
    fixtures = json.loads(factorial.serialized(fixtures))
    files = ('experiments/mobile_combined_poster_replication.py',
             'experiments/single_arm_pad_numeric_live.py', 'experiments/single_arm_nominal_tracker.py',
             'experiments/continuous_front_catch.py', 'experiments/mpc_ball_catch.py',
             'controllers/catching_mpc.py', 'controllers/arm_reference_tracker.py',
             'controllers/deadline_arm_filter.py')
    qp_backend = dict(version=getattr(osqp, '__version__', 'project-local ctypes OSQP 1.0.0'),
                      module_sha256=sha256(Path(osqp.__file__).read_bytes()).hexdigest())
    if not hasattr(osqp, '__version__'):
        local_solver = ROOT / '_local_deps' / 'osqp_src' / 'osqp_local.dll'
        qp_backend['solver_binary_sha256'] = sha256(local_solver.read_bytes()).hexdigest()
    settings = dict(
        schema=1, platform='mobile', cohort='poster_replication', seeds=list(SEEDS),
        cadence_s=PERIOD_S, scheduled_per_cell=13*len(SEEDS),
        modes=list(MODES), treatment_by_mode=json.loads(factorial.serialized(CELLS)),
        contrasts=json.loads(factorial.serialized(CONTRASTS)),
        layout_sha256=pad.manifest_sha256(fixtures),
        preflight_profiles_sha256=pad.manifest_sha256(check['profiles']),
        source_sha256={path: sha256((ROOT/path).read_bytes()).hexdigest() for path in files},
        instrument='Same original numeric contact probe and same nominal-tracker/launch observer in all three arms.',
        common_launch='Captured from physical flight joint before the first native integration. Outcome-dependent common prefixes are descriptive.',
        score='Whole scheduled tape with unlaunched slots scored zero. Fixed post-touch/release behavior and shared MPC/hand.',
        bootstrap='10,000 paired whole-sequence bootstrap draws, seed 7127 and percentile 95% intervals.',
        runtime=dict(mujoco=mujoco.mj_versionString(), qp=qp_backend))
    return settings, fixtures, check['profiles']


class AuditedTracker(nominal.InstrumentedTracker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tracking_law_counts = Counter()

    def command(self, data, reference, stamp):
        prior = self.active_steps
        super().command(data, reference, stamp)
        if self.active_steps != prior:
            if self.mode != self.selected:
                raise ValueError('The recorded active incoming tick used the wrong nominal law')
            self.tracking_law_counts[self.mode] += 1
        elif self.mode != 'inverse':
            raise ValueError('A treatment changed nominal tracking outside active pre-touch interception')


def run_cell(fixture, mode, profiles):
    selected, material = CELLS[mode]
    original_compare = pad.sequence.compare
    trackers = []
    actual_launches = []

    def make_tracker(*args, **kwargs):
        tracker = AuditedTracker(*args, selected=selected, **kwargs)
        trackers.append(tracker)
        return tracker

    def compare(*args, record_frame, **kwargs):
        if 'tracker_type' in kwargs:
            raise ValueError('The stock comparison unexpectedly has a second tracker override')
        visited = False

        def record(model, data, info, observer, tracker):
            nonlocal visited
            if not visited:
                if info['first_contact_s'] is not None or info['plans_applied'] != 0:
                    raise ValueError('The first recorded physical frame is already after interception')
                flight = data.joint('flight')
                actual_launches.append(dict(time_s=float(data.time), qpos=flight.qpos.tolist(),
                                            qvel=flight.qvel.tolist()))
                visited = True
            return record_frame(model, data, info, observer, tracker)

        # pad.run_policy captures this function as its underlying compare, then
        # composes its own contact callback before this wrapper is reached.
        return original_compare(*args, record_frame=record, tracker_type=make_tracker, **kwargs)

    with patch.object(pad.sequence, 'compare', compare):
        trial = pad.run_policy('mobile', fixture, material, None)
    factorial.verify_rows(trial, fixture)
    if (trial['profile'] != profiles[material] or trial['world_launches_sha256'] != fixture['world_launches_sha256']
            or len(trackers) != len(trial['rows']) or len(actual_launches) != len(trial['rows'])):
        raise ValueError('Material, frozen world trajectory, or composed telemetry is missing')
    for index, (row, tracker, launch) in enumerate(zip(trial['rows'], trackers, actual_launches, strict=True)):
        _, p, v, _, _ = fixture['launches'][index]
        if (abs(launch['time_s'] - index*PERIOD_S) > EPS
                or launch['qpos'] != [*p, 1., 0., 0., 0.] or launch['qvel'] != [*v, 0., 0., 0.]):
            raise ValueError('An actual native launch differed from the common frozen physical command')
        if 'numeric_contact' not in row or (row['numeric_contact'] is None) != (row['contact_s'] is None):
            raise ValueError('The stock numeric contact hook was lost in the composed run')
        tracked = tracker.summary()
        if sum(tracker.tracking_law_counts.values()) != tracked['steps']:
            raise ValueError('Incoming law usage and native exposed steps disagree')
        first = tracked['first']
        if first is not None and (
                row['forecast_s'] is None or row['plan_s'] is None
                or first['time_s'] + EPS < max(row['forecast_s'], row['plan_s'])
                or row['contact_s'] is not None and first['time_s'] > row['contact_s'] + EPS):
            raise ValueError('The changed incoming control law ran before delivery or after touch')
        row['nominal_tracker'] = dict(**tracked, actual_incoming_law_counts=dict(tracker.tracking_law_counts))
    trial.update(tracking_recipe=selected, material_recipe=material, actual_world_launches=actual_launches,
                 actual_world_launches_sha256=pad.manifest_sha256(actual_launches))
    return trial


def union_block(episode):
    rows = {mode: episode['trials'][mode]['rows'] for mode in MODES}
    return [{mode: group[i] if i < len(group) else None for mode, group in rows.items()}
            for i in range(len(episode['launcher']))]


def pair_metrics(blocks, left, right):
    pairs = [(slot[left], slot[right]) for block in blocks for slot in block]
    result = scores(pairs)
    n = len(pairs)
    for response, values in result.items():
        def delta(block):
            return sum(int(bool(slot[right] and slot[right][response]))
                       - int(bool(slot[left] and slot[left][response])) for slot in block)

        values.update(difference_pp=100.*sum(delta(block) for block in blocks)/n,
                      sequence_bootstrap_95_pp=cluster_interval(blocks, lambda block: 100.*delta(block), len))
    common = [(a, b) for a, b in pairs if a is not None and b is not None]
    result['common_physically_launched'] = dict(count=len(common), **scores(common))
    result['planned'] = n
    return result


def summarize(episodes):
    blocks = [union_block(ep) for ep in episodes]
    scheduled = sum(map(len, blocks))
    totals = {}
    for mode in MODES:
        trials = [ep['trials'][mode] for ep in episodes]
        rows = [row for trial in trials for row in trial['rows']]
        exposed = [row['nominal_tracker'] for row in rows if row['nominal_tracker']['steps']]
        q = sum(row['qualified'] for row in rows)
        totals[mode] = dict(scheduled=scheduled, launched=len(rows), touched=sum(row['contact_s'] is not None for row in rows),
                            held=sum(row['held'] for row in rows), qualified=q,
                            qualified_per_scheduled_minute=60.*q/(scheduled*PERIOD_S),
                            cadence_stops=sum(trial['cadence_failure'] is not None for trial in trials),
                            mpc_20ms_misses=sum(row['qp_overruns'] for row in rows),
                            arm_2ms_misses=sum(row['arm_deadline_misses'] for row in rows),
                            active_incoming_2ms_misses=sum(item['missed'] for item in exposed),
                            active_incoming_steps=sum(item['steps'] for item in exposed),
                            median_tracking_rmse_rad=float(np.median([item['tracking_rmse_rad'] for item in exposed]))
                            if exposed else None)
    same_inputs = {}
    for label, (left, right) in CONTRASTS.items():
        matches, on_time, changed = 0, 0, 0
        for block in blocks:
            for slot in block:
                a, b = (slot[mode]['nominal_tracker']['first'] if slot[mode] else None for mode in (left, right))
                if a is None or b is None or (a['time_s'], a['input_sha256']) != (b['time_s'], b['input_sha256']):
                    continue
                matches += 1
                if a['late'] or b['late']:
                    continue
                on_time += 1
                changed += max(abs(x-y) for x, y in zip(a['applied_target'], b['applied_target'], strict=True)) > EPS
        same_inputs[label] = dict(same_first_input=matches, on_time=on_time, changed_first_setpoint=changed)
    common = [slot for block in blocks for slot in block if all(slot[mode] is not None for mode in MODES)]
    return dict(planned_per_cell=scheduled, completed_tapes=len(episodes), by_cell=totals,
                contrasts={name: pair_metrics(blocks, *pair) for name, pair in CONTRASTS.items()},
                same_input_first_command=same_inputs,
                common_all_three_physically_launched=dict(count=len(common),
                    held={mode: sum(slot[mode]['held'] for slot in common) for mode in MODES},
                    qualified={mode: sum(slot[mode]['qualified'] for slot in common) for mode in MODES}))


def verify_triplet(episode):
    branches = list(episode['trials'].values())
    if len({trial['initial_state_sha256'] for trial in branches}) != 1:
        raise ValueError('Material/tracking cells used different initial hardware state')
    shared = min(len(trial['actual_world_launches']) for trial in branches)
    common = branches[0]['actual_world_launches'][:shared]
    if any(trial['actual_world_launches'][:shared] != common for trial in branches):
        raise ValueError('Common actual physical launches differ across treatment')
    pairwise = {}
    if len(branches) == len(MODES):
        for name, pair in CONTRASTS.items():
            a, b = (episode['trials'][mode]['actual_world_launches'] for mode in pair)
            n = min(len(a), len(b))
            if a[:n] != b[:n]:
                raise ValueError('Pairwise physically realized launch prefixes differ')
            pairwise[name] = dict(count=n, sha256=pad.manifest_sha256(a[:n]))
    episode['common_actual_launches'] = dict(
        count=shared, sha256=pad.manifest_sha256(common), pairwise=pairwise)


def run(output, limit, settings, fixtures, profiles):
    record = (pad.ready.read_checkpoint(output) if output.exists()
              else dict(settings=settings, episodes=[], complete=False))
    episodes = record['episodes']
    if record['settings'] != settings or len(episodes) > len(fixtures):
        raise ValueError('Checkpoint does not match the frozen three-condition trial')
    for ep, fixture in zip(episodes, fixtures):
        if any(ep[key] != fixture[key] for key in ('seed', 'launcher', 'groups', 'order', 'world_launches_sha256')):
            raise ValueError('Checkpoint changed a frozen fixture')
        if list(ep['trials']) != ep['order'][:len(ep['trials'])]:
            raise ValueError('Checkpoint changed randomized physical cell order')
        if ep['trials']:
            verify_triplet(ep)
    finished = 0
    for i, fixture in enumerate(fixtures):
        if i == len(episodes):
            ep = dict({key: value for key, value in fixture.items() if key != 'launches'}, trials={})
            episodes.append(ep)
        ep = episodes[i]
        if len(ep['trials']) == len(MODES):
            continue
        for mode in ep['order']:
            if mode in ep['trials']:
                continue
            trial = run_cell(fixture, mode, profiles)
            ep['trials'][mode] = trial
            verify_triplet(ep)
            done = [tape for tape in episodes if len(tape['trials']) == len(MODES)]
            record['complete'] = len(done) == len(fixtures)
            if len(ep['trials']) == len(MODES):
                record['summary'] = summarize(done)
            pad.ready.write_checkpoint(output, record)
            print(ep['seed'], mode, len(trial['rows']), sum(row['held'] for row in trial['rows']),
                  sum(row['qualified'] for row in trial['rows']), flush=True)
        finished += 1
        if limit is not None and finished >= limit:
            break


def self_test(fixture, profiles):
    """Drive the composed native functions against a zero-step one-launch fixture."""
    interception = {}
    shot_rows = []
    model, data, _, _ = pad.mobile.prepare_sequence()

    def fake_run_case(*args, step_observer, arm_acceleration_observer, **kwargs):
        if not isinstance(arm_acceleration_observer.__self__, pad.ImpactProbe):
            raise ValueError('Numeric contact telemetry did not reach the patched physical case')
        interception['material_hook'] = True
        interception['composed_step_observer'] = callable(step_observer)

    def base_compare(m, seed, case, p, v, *args, tracker_type, record_frame, trial_options, **kwargs):
        tracker = tracker_type(m, SimpleNamespace(estimate=None), True, fast=True, refine=True)
        interception['nominal_hook'] = isinstance(tracker, AuditedTracker) and tracker.selected == 'inverse'
        record_frame(m, data, dict(first_contact_s=None, plans_applied=0), None, tracker)
        pad.contact_preview.run_case(step_observer=lambda *args: None, **trial_options)

    def fake_sequence(m, state, launches, **kwargs):
        seed = fixture['seed']
        heading, p, v, target, inbound = launches[0]
        state.joint('flight').qpos[:] = [*p, 1., 0., 0., 0.]
        state.joint('flight').qvel[:] = [*v, 0., 0., 0.]
        pad.sequence.compare(m, seed, 0, p, v, record_frame=lambda *a: None)
        shot_rows.append(dict(shot=1, launch_s=0., heading_deg=heading, launch=p.tolist(),
                              designed_point=target.tolist(), inbound_at_plane=inbound.tolist(),
                              forecast_s=None, plan_s=None, contact_s=None, peak_speed=0.,
                              peak_accel=0., margin=.5, force_fraction=.2, held=0, qualified=0))

    def fake_mobile(seed, tape, policy):
        launches = [(heading, *(np.asarray(vector) for vector in vectors))
                    for heading, *vectors in fixture['launches']]
        pad.mobile_core.run_observed_sequence(model, data, launches)
        return dict(rows=shot_rows, cadence_failure='Dry fixture ends after one physical launch assignment',
                    initial_state_sha256='synthetic')

    with (patch.object(mujoco, 'mj_step', side_effect=AssertionError('No physics in triplet self-test')),
          patch.object(pad.sequence, 'compare', base_compare),
          patch.object(pad.sequence, 'run_observed_sequence', fake_sequence),
          patch.object(pad.contact_preview, 'run_case', fake_run_case),
          patch.object(pad.mobile, 'run_policy', fake_mobile)):
        trial = run_cell(fixture, 'id_k75', profiles)
    if not all(interception.values()) or len(interception) != 3 or len(trial['actual_world_launches']) != 1:
        raise ValueError('Dry test did not verify all composed native instrumentation')
    return dict(physics_steps=0, composed=interception, preintegration_physical_launch_snapshot=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--episodes-this-run', type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--plan-only', action='store_true')
    mode.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.episodes_this_run is not None and (args.episodes_this_run < 1 or args.plan_only or args.self_test):
        parser.error('--episodes-this-run takes a positive count for a physical run')
    settings, fixtures, profiles = fixture_plan()
    if args.plan_only or args.self_test:
        print(factorial.serialized(dict(settings=settings, fixtures=fixtures, profiles=profiles,
            physics_steps=0, self_test=self_test(fixtures[0], profiles) if args.self_test else None)))
        return
    run(args.output, args.episodes_this_run, settings, fixtures, profiles)


if __name__ == '__main__':
    main()
