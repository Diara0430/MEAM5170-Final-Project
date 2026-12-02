"""Separate reference-state inverse dynamics from desired-velocity feedforward."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import osqp

from controllers.arm_reference_tracker import ArmReferenceTracker
from experiments import fixed_heading_ready as checkpoint
from experiments import single_arm_nominal_tracker as nominal
from experiments.mixed_mobile_observed_catch import prepare_sequence, short_launch
from experiments.mobile_plan_gated_preshape import PERIOD_S
from experiments.mobile_preshape_transfer import confirmation_tape
from experiments.single_arm_evidence_audit import cluster_interval, scores
from experiments.wide_observed_catch import launch_conditions


CELLS = ('pd_gravity', 'bias_velocity', 'inverse_no_velocity', 'inverse')
DESIGN = {
    'pd_gravity': ('measured_bias', False),
    'bias_velocity': ('measured_bias', True),
    'inverse_no_velocity': ('reference_inverse', False),
    'inverse': ('reference_inverse', True),
}
COHORTS = {
    'development': tuple(range(22721, 22729)),
    'confirmation': tuple(range(22701, 22717)),
    'replication': tuple(range(22801, 22833)),
}
CONTRASTS = {
    'dynamics_without_velocity': ('pd_gravity', 'inverse_no_velocity'),
    'dynamics_with_velocity': ('bias_velocity', 'inverse'),
    'velocity_with_bias': ('pd_gravity', 'bias_velocity'),
    'velocity_with_inverse': ('inverse_no_velocity', 'inverse'),
    'original_endpoints': ('pd_gravity', 'inverse'),
}
WEIGHTS = {
    'dynamics_main': (-.5, -.5, .5, .5),
    'velocity_main': (-.5, .5, -.5, .5),
    'dynamics_by_velocity': (1., -1., -1., 1.),
}
ORIGINAL_COMMAND = ArmReferenceTracker.command
EPS = 1.e-8


def inverse_torque(tracker, data, position, speed, acceleration):
    probe = tracker.inverse
    probe.qpos[:] = data.qpos
    probe.qvel[:] = data.qvel
    probe.qacc[:] = 0.
    if tracker.base_acceleration is not None:
        dofs, base_acceleration = tracker.base_acceleration
        probe.qacc[dofs] = base_acceleration
    probe.qpos[tracker.qadr] = position
    probe.qvel[tracker.dofs] = speed
    probe.qacc[tracker.dofs] = acceleration
    probe.joint('flight').qpos[:3] = [3., 3., 3.]
    mujoco.mj_inverse(tracker.model, probe)
    return probe.qfrc_inverse[tracker.dofs]


def command(tracker, data, plan, stamp):
    # The existing code owns both endpoints, including all handling outside exposure.
    if tracker.mode in nominal.MODES:
        return ORIGINAL_COMMAND(tracker, data, plan, stamp)

    position, speed, acceleration = plan.reference(stamp)
    if tracker.mode == 'bias_velocity':
        torque = data.qfrc_bias[tracker.dofs] + tracker.kd * speed
    elif tracker.mode == 'inverse_no_velocity':
        torque = inverse_torque(tracker, data, position, speed, acceleration)
    else:
        raise ValueError(f'Unexpected nominal tracker factor cell {tracker.mode!r}')

    target = position + torque / tracker.kp
    limits = tracker.model.actuator_ctrlrange[tracker.ids]
    clipped = np.clip(target, limits[:, 0], limits[:, 1])
    tracker.clipped_steps += int(np.any(clipped != target))
    data.qfrc_applied[tracker.dofs] = 0.
    data.ctrl[tracker.ids] = clipped


class DoseTracker(nominal.InstrumentedTracker):
    """Save the first filter input after command timing and before plant stepping."""

    def command(self, data, ref, stamp):
        first = self.first_command
        super().command(data, ref, stamp)
        if first is not None or self.first_command is None:
            return
        used_preview = bool(self.enabled and self.last_near_t == stamp)
        view = self.robot_with_estimate if used_preview else data
        q_ref, v_ref, a_ref = ref.reference(stamp)
        self.first_command['nominal_inputs'] = dict(
            qpos=view.qpos.tolist(), qvel=view.qvel.tolist(),
            reference_q_rad=q_ref.tolist(), reference_v_rad_s=v_ref.tolist(),
            reference_a_rad_s2=a_ref.tolist(), measured_bias_Nm=view.qfrc_bias[self.dofs].tolist(),
            base_acceleration=None if self.base_acceleration is None else
            [np.asarray(self.base_acceleration[0]).tolist(), np.asarray(self.base_acceleration[1]).tolist()],
            uses_delivered_contact_preview=used_preview)


def fixture_order(index):
    # Each Williams row has every cell once. Over a full cycle every
    # ordered adjacent pair occurs once. Both seed parities see every row.
    shift = (index // 2 + 2 * (index % 2)) % 4
    return [CELLS[(cell + shift) % 4] for cell in (0, 1, 3, 2)]


def serialized(value):
    return json.dumps(value, separators=(',', ':'), allow_nan=False)


def frozen_layout(cohort):
    model, _, options, _ = prepare_sequence()
    layout = []
    for index, seed in enumerate(COHORTS[cohort]):
        tape, groups = confirmation_tape(seed)
        launches = [short_launch(model, spec) if kind == 'short'
                    else launch_conditions(model, options['intercept_origin'], spec) for kind, spec in tape]
        world = [[heading, *[value.tolist() for value in vectors]] for heading, *vectors in launches]
        if len(world) != 13 or len(groups) != 13:
            raise ValueError('The mobile factorial schedule must have thirteen throws per seed')
        layout.append(dict(seed=seed, tape=tape, groups=groups, order=fixture_order(index),
                           launches=world, launcher_world_sha256=sha256(serialized(world).encode()).hexdigest()))
    for parity in (0, 1):
        positions = [Counter(record['order'][position] for record in layout[parity::2])
                     for position in range(len(CELLS))]
        if any(set(histogram) != set(CELLS) or len(set(histogram.values())) != 1 for histogram in positions):
            raise ValueError('Counterbalancing failed within launcher parity')
    transitions = Counter((a, b) for record in layout for a, b in zip(record['order'], record['order'][1:]))
    if len(transitions) != 12 or len(set(transitions.values())) != 1:
        raise ValueError('Counterbalancing does not cover every ordered condition pair equally')
    return json.loads(serialized(layout))


def self_test():
    model, plant, _, _ = prepare_sequence()
    tracker = ArmReferenceTracker(model)
    kp, kd = tracker.kp, tracker.kd
    speed = np.linspace(-.51, .57, 7)
    acceleration = np.linspace(-.91, .57, 7)
    position = plant.qpos[tracker.qadr].copy() + np.linspace(-.04, .05, 7)
    plant.qvel[tracker.dofs] = np.linspace(.32, -.37, 7)
    mujoco.mj_forward(model, plant)
    bias = plant.qfrc_bias[tracker.dofs].copy()
    limits = model.actuator_ctrlrange[tracker.ids]

    def evaluate(mode, invoke, ref):
        branch = mujoco.MjData(model)
        mujoco.mj_copyData(branch, model, plant)
        branch.qfrc_applied[tracker.dofs] = 4.
        impl = ArmReferenceTracker(model)
        impl.mode = mode
        invoke(impl, branch, ref, 0.)
        if any(branch.qfrc_applied[tracker.dofs] != 0.):
            raise ValueError('Nominal tracker applied arm torque outside the servo')
        return branch.ctrl[tracker.ids].copy(), impl.clipped_steps, impl

    cases = {}
    for label, q in (('interior', position), ('saturated', position + 10.)):
        ref = SimpleNamespace(reference=lambda t: (q, speed, acceleration))
        targets = {mode: evaluate(mode, command, ref) for mode in CELLS}
        for mode in nominal.MODES:
            original, clipped, _ = evaluate(mode, ORIGINAL_COMMAND, ref)
            np.testing.assert_array_equal(targets[mode][0], original)
            assert targets[mode][1] == clipped
        model_torque = targets['inverse'][2].inverse.qfrc_inverse[tracker.dofs]
        np.testing.assert_array_equal(targets['inverse_no_velocity'][2].inverse.qfrc_inverse[tracker.dofs],
                                      model_torque)
        terms = (bias, bias + kd*speed, model_torque, model_torque + kd*speed)
        for mode, term in zip(CELLS, terms, strict=True):
            predicted = np.clip(q + term / kp, limits[:, 0], limits[:, 1])
            np.testing.assert_allclose(targets[mode][0], predicted, rtol=0., atol=1.e-12)
        if label == 'interior':
            assert all(count == 0 for _, count, _ in targets.values())
            for left, right in (CELLS[:2], CELLS[2:]):
                np.testing.assert_allclose(targets[right][0] - targets[left][0], kd*speed/kp,
                                           rtol=0., atol=1.e-12)
            assert np.max(np.abs(targets[CELLS[2]][0] - targets[CELLS[0]][0])) > EPS
        else:
            assert all(count == 1 for _, count, _ in targets.values())
        cases[label] = dict(clipped_steps={mode: value[1] for mode, value in targets.items()},
                            servo_target_rad={mode: value[0].tolist() for mode, value in targets.items()})
    zero_ref = SimpleNamespace(reference=lambda t: (position, np.zeros(7), acceleration))
    for left, right in (CELLS[:2], CELLS[2:]):
        np.testing.assert_array_equal(evaluate(left, command, zero_ref)[0], evaluate(right, command, zero_ref)[0])
    return dict(physics_steps=0, both_original_endpoints_bitwise_equal=True,
                zero_reference_velocity_has_exact_zero_dose=True,
                nominal_velocity_delta_rad=(kd*speed/kp).tolist(), cases=cases)


def verify_rows(trial, fixture):
    if len(trial['rows']) > len(fixture['launches']):
        raise ValueError('Recorded rows exceed the scheduled tape')
    for index, row in enumerate(trial['rows']):
        heading, position, _, target, inbound = fixture['launches'][index]
        if (row['shot'] != index + 1 or abs(row['launch_s'] - PERIOD_S * index) > EPS
                or (row['heading_deg'], row['launch'], row['designed_point'], row['inbound_at_plane'])
                != (heading, position, target, inbound)):
            raise ValueError(f'Different realized world launcher: seed {fixture["seed"]} ball {index+1}')
        qualified = bool(row['held'] and row['peak_speed'] <= 1. and row['peak_accel'] <= 4.
                         and row['margin'] >= 0. and row['force_fraction'] <= 1.000001)
        if bool(row['qualified']) != qualified:
            raise ValueError('A stored outcome differs from native seven-axis qualification')
    if len(trial['rows']) != len(fixture['launches']) and trial['cadence_failure'] is None:
        raise ValueError('A missing launch was unaccounted for')


def first_command_dose(episodes):
    effects = {}
    for left, right in combinations(CELLS, 2):
        compared = matches = on_time = 0
        dose = []
        for ep in episodes:
            rows = [ep['trials'][mode]['rows'] for mode in (left, right)]
            for a, b in zip(*rows):
                x, y = (row['nominal_tracker']['first'] for row in (a, b))
                if x is None or y is None:
                    continue
                compared += 1
                if x['time_s'] != y['time_s'] or x['input_sha256'] != y['input_sha256']:
                    continue
                matches += 1
                if x['late'] or y['late']:
                    continue
                on_time += 1
                before, after = (np.asarray(item['applied_target']) for item in (x, y))
                dose.append(float(np.max(np.abs(after - before))))
        effects[f'{left}__to__{right}'] = dict(
            both_exposed=compared, same_time_and_input=matches, matched_on_time=on_time,
            different_issued_commands=sum(item > EPS for item in dose),
            max_per_command_delta_rad_min_median_max=(
                [min(dose), median(dose), max(dose)] if dose else None))
    all_four = []
    for ep in episodes:
        rows = [ep['trials'][mode]['rows'] for mode in CELLS]
        for shot, same_ball in enumerate(zip(*rows), start=1):
            events = [row['nominal_tracker']['first'] for row in same_ball]
            if any(event is None or event['late'] for event in events):
                continue
            if len({(event['time_s'], event['input_sha256']) for event in events}) != 1:
                continue
            nominal_inputs = [event['nominal_inputs'] for event in events]
            all_four.append(dict(
                seed=ep['seed'], shot=shot, time_s=events[0]['time_s'], input_sha256=events[0]['input_sha256'],
                nominal_inputs_equal=all(item == nominal_inputs[0] for item in nominal_inputs[1:]),
                issued_rad={mode: event['applied_target'] for mode, event in zip(CELLS, events, strict=True)},
                rmse_rad={mode: row['nominal_tracker']['tracking_rmse_rad']
                          for mode, row in zip(CELLS, same_ball, strict=True)}))
    return dict(pairwise=effects, quadruple_equal_input_on_time=all_four)


def analyze(blocks):
    scheduled = sum(len(block) for block in blocks)
    rows = {mode: [row[mode] for block in blocks for row in block if row[mode] is not None]
            for mode in CELLS}
    by_cell = {}
    for mode, values in rows.items():
        exposed = [row['nominal_tracker'] for row in values if row['nominal_tracker']['steps']]
        by_cell[mode] = dict(
            scheduled=scheduled, launched=len(values), observed=sum(row['forecast_s'] is not None for row in values),
            planned=sum(row['plan_s'] is not None for row in values), touched=sum(row['contact_s'] is not None for row in values),
            held=sum(row['held'] for row in values), qualified=sum(row['qualified'] for row in values),
            qualified_per_scheduled_minute=sum(row['qualified'] for row in values)*60./(scheduled*PERIOD_S),
            mpc_20ms_misses=sum(row['qp_overruns'] for row in values),
            arm_2ms_misses=sum(row['arm_deadline_misses'] for row in values),
            incoming_2ms_misses=sum(event['missed'] for event in exposed),
            exposed_shots=len(exposed), exposed_shot_rmse_median_rad=(
                median(event['tracking_rmse_rad'] for event in exposed) if exposed else None))
    effects = {}
    for key, weights in WEIGHTS.items():
        effects[key] = {}
        for outcome in ('held', 'qualified'):
            def weighted(block):
                return sum(weight * bool(slot[mode] and slot[mode][outcome])
                           for slot in block for mode, weight in zip(CELLS, weights, strict=True))

            net = sum(weighted(block) for block in blocks)
            effects[key][outcome] = dict(
                delta_pp=100*net/scheduled,
                sequence_bootstrap_95_pp=cluster_interval(blocks, lambda block: 100*weighted(block), len))
    contrasts = {}
    for key, (left, right) in CONTRASTS.items():
        pairs = [(slot[left], slot[right]) for block in blocks for slot in block]
        contrast = scores(pairs)
        for outcome, result in contrast.items():
            def delta(block):
                return sum(int(bool(slot[right] and slot[right][outcome]))
                           - int(bool(slot[left] and slot[left][outcome])) for slot in block)

            result.update(
                delta_pp=100*sum(delta(block) for block in blocks)/scheduled,
                sequence_bootstrap_95_pp=cluster_interval(blocks, lambda block: 100*delta(block), len))
        contrasts[key] = contrast
    return dict(scheduled_per_cell=scheduled, by_cell=by_cell, main_effects_and_interaction=effects, contrasts=contrasts)


def summarize(episodes):
    blocks = []
    for ep in episodes:
        branches = {mode: ep['trials'][mode]['rows'] for mode in CELLS}
        blocks.append([{mode: rows[i] if i < len(rows) else None for mode, rows in branches.items()}
                       for i in range(len(ep['tape']))])
    groups = sorted({group for ep in episodes for group in ep['groups']})
    return dict(all=analyze(blocks),
                by_flight_group={group: analyze([[row for row, label in zip(block, ep['groups'], strict=True)
                                                  if label == group]
                                                 for block, ep in zip(blocks, episodes, strict=True)])
                                 for group in groups},
                same_input_first_command=first_command_dose(episodes),
                cadence_stops={mode: sum(ep['trials'][mode]['cadence_failure'] is not None for ep in episodes)
                               for mode in CELLS})


def settings_for(cohort, layout):
    runtime_root = Path(__file__).resolve().parents[1]
    paths = ('experiments/single_arm_nominal_tracker_factorial.py',
             'experiments/single_arm_nominal_tracker.py', 'experiments/mpc_ball_catch.py',
             'controllers/arm_reference_tracker.py', 'controllers/contact_preview.py',
             'controllers/deadline_arm_filter.py', 'controllers/catching_mpc.py')
    version = getattr(osqp, '__version__', None)
    backend = {'kind': 'public'}
    if version is None:
        wrapper = runtime_root / '_local_deps' / 'native' / 'osqp.py'
        library = runtime_root / '_local_deps' / 'osqp_src' / 'osqp_local.dll'
        if Path(osqp.__file__).resolve() != wrapper or not library.is_file():
            raise ValueError('Could not identify the non-versioned OSQP backend used by this run')
        version = '1.0.0-local-ctypes'
        backend = dict(kind='local_ctypes', wrapper_sha256=sha256(wrapper.read_bytes()).hexdigest(),
                       dll_sha256=sha256(library.read_bytes()).hexdigest())
    return dict(schema=1, platform='mobile', cohort=cohort, seeds=list(COHORTS[cohort]),
                cadence_s=PERIOD_S, cells=json.loads(serialized(DESIGN)),
                cell_order=list(CELLS), layout_sha256=sha256(serialized(layout).encode()).hexdigest(),
                scheduled_per_cell=sum(len(fixture['tape']) for fixture in layout),
                order_design='Williams crossing, balanced by seed parity',
                phase='Applied incoming MPC reference before first completed touch only.',
                unchanged='Original mobile plan-gated hand, measured deadlines, preview/filter and release.',
                primary='Seven-axis qualified held per scheduled slot. Factorial effect weights frozen before execution.',
                contrasts=json.loads(serialized(CONTRASTS)), weights=json.loads(serialized(WEIGHTS)),
                bootstrap='Whole-sequence paired percentile bootstrap, native seed 7127, 10000 draws.',
                dose_audit='First nominal input vectors copied after the 2 ms gate. No extra inverse model call during rollout.',
                source_sha256={path: sha256((runtime_root / path).read_bytes()).hexdigest() for path in paths},
                runtime=dict(mujoco=mujoco.__version__, osqp=version, osqp_backend=backend, numpy=np.__version__))


def run(layout, settings, output, limit):
    if output.exists():
        report = checkpoint.read_checkpoint(output)
    else:
        report = dict(settings=settings, episodes=[], complete=False)
    episodes = report['episodes']
    if report['settings'] != settings or len(episodes) > len(layout):
        raise ValueError('Checkpoint does not match the frozen factorial protocol')
    for fixture, ep in zip(layout, episodes):
        for key in ('seed', 'tape', 'groups', 'order', 'launcher_world_sha256'):
            if ep[key] != fixture[key]:
                raise ValueError(f'Checkpoint changed fixture field {key}')
        if list(ep['trials']) != ep['order'][:len(ep['trials'])]:
            raise ValueError('Checkpoint does not follow the counterbalanced order')
        for trial in ep['trials'].values():
            verify_rows(trial, fixture)
    finished = 0
    for i, fixture in enumerate(layout):
        if i == len(episodes):
            episodes.append(dict(seed=fixture['seed'], tape=fixture['tape'], groups=fixture['groups'],
                                 order=fixture['order'], launcher_world_sha256=fixture['launcher_world_sha256'],
                                 trials={}))
        ep = episodes[i]
        if len(ep['trials']) == len(CELLS):
            continue
        for mode in ep['order']:
            if mode in ep['trials']:
                continue
            with (patch.object(ArmReferenceTracker, 'command', command),
                  patch.object(nominal, 'InstrumentedTracker', DoseTracker)):
                trial = nominal.run_tape('mobile', ep['seed'], ep['tape'], mode, None)
            verify_rows(trial, fixture)
            if ep['trials'] and trial['initial_state_sha256'] != next(iter(ep['trials'].values()))['initial_state_sha256']:
                raise ValueError('Four-way paired initial physics states differ')
            ep['trials'][mode] = trial
            done = [record for record in episodes if len(record['trials']) == len(CELLS)]
            report['complete'] = len(done) == len(layout)
            if done and len(ep['trials']) == len(CELLS):
                report['summary'] = summarize(done)
            checkpoint.write_checkpoint(output, report)
            print(ep['seed'], mode, len(trial['rows']), sum(row['held'] for row in trial['rows']),
                  sum(row['qualified'] for row in trial['rows']), flush=True)
        finished += 1
        if limit is not None and finished >= limit:
            break


def nominal_dose(path):
    data = path.read_bytes()
    report = json.loads(data)
    model, _, _, _ = prepare_sequence()
    tracker = ArmReferenceTracker(model)
    probe = mujoco.MjData(model)
    if report['settings']['cells'] != json.loads(serialized(DESIGN)):
        raise ValueError('Nominal-dose input is not a compatible factorial archive')
    episodes = {record['seed']: record for record in report['episodes']}
    samples = []
    for match in report['summary']['same_input_first_command']['quadruple_equal_input_on_time']:
        if not match['nominal_inputs_equal']:
            continue
        row = episodes[match['seed']]['trials'][CELLS[0]]['rows'][match['shot'] - 1]
        inputs = row['nominal_tracker']['first']['nominal_inputs']
        probe.qpos[:] = inputs['qpos']
        probe.qvel[:] = inputs['qvel']
        tracker.base_acceleration = inputs['base_acceleration']
        q, v, a = (np.asarray(inputs[key]) for key in
                   ('reference_q_rad', 'reference_v_rad_s', 'reference_a_rad_s2'))
        inv = inverse_torque(tracker, probe, q, v, a)
        bias = np.asarray(inputs['measured_bias_Nm'])
        dyn = (inv - bias) / tracker.kp
        vel = tracker.kd * v / tracker.kp
        samples.append(dict(seed=match['seed'], shot=match['shot'], time_s=match['time_s'],
                            uses_delivered_contact_preview=inputs['uses_delivered_contact_preview'],
                            nominal_dynamics_delta_rad=dyn.tolist(), nominal_velocity_delta_rad=vel.tolist(),
                            max_abs_dynamics_delta_rad=float(np.max(np.abs(dyn))),
                            max_abs_velocity_delta_rad=float(np.max(np.abs(vel))),
                            issued_rad=match['issued_rad']))
    result = dict(archive_sha256=sha256(data).hexdigest(), archive_complete=report['complete'],
                  physics_steps=0, same_input_on_time_nominally_identical_quadruples=len(samples),
                  zero_velocity_term=sum(s['max_abs_velocity_delta_rad'] <= EPS for s in samples),
                  dynamics_larger_inf_norm=sum(s['max_abs_dynamics_delta_rad'] > s['max_abs_velocity_delta_rad'] + EPS
                                                for s in samples),
                  velocity_larger_inf_norm=sum(s['max_abs_velocity_delta_rad'] > s['max_abs_dynamics_delta_rad'] + EPS
                                                for s in samples),
                  samples=samples,
                  scope='Unclipped nominal setpoint increments. Actual filtered/issued control remains separately labelled.')
    for term in ('dynamics', 'velocity'):
        result[f'{term}_median_abs_axis_delta_rad'] = np.median(
            np.abs([sample[f'nominal_{term}_delta_rad'] for sample in samples]), axis=0).tolist() if samples else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', choices=COHORTS)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--episodes-this-run', type=int)
    probe = parser.add_mutually_exclusive_group()
    probe.add_argument('--plan-only', action='store_true')
    probe.add_argument('--self-test', action='store_true')
    probe.add_argument('--nominal-dose-from', type=Path)
    args = parser.parse_args()
    if args.nominal_dose_from is not None:
        if args.cohort is not None or args.episodes_this_run is not None:
            parser.error('--nominal-dose-from uses the saved cohort and takes no physics arguments')
        payload = serialized(nominal_dose(args.nominal_dose_from))
        if args.output is None:
            print(payload)
        else:
            args.output.write_text(payload+'\n', encoding='utf-8')
        return
    if args.cohort is None:
        parser.error('--cohort is required for a physical run, planning or self-test')
    if args.episodes_this_run is not None and (args.episodes_this_run < 1 or args.plan_only or args.self_test):
        parser.error('--episodes-this-run requires a positive count and the physical runner')
    layout = frozen_layout(args.cohort)
    settings = settings_for(args.cohort, layout)
    if args.plan_only or args.self_test:
        result = dict(settings=settings, layout=layout, physics_steps=0)
        if args.self_test:
            result['nominal_equivalence'] = self_test()
        print(serialized(result))
        return
    run(layout, settings, args.output or nominal.RUNS / f'single_arm_nominal_tracker_factorial_{args.cohort}.json',
        args.episodes_this_run)


if __name__ == '__main__':
    main()
