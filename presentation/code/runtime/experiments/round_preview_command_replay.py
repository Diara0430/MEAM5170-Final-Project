"""Compare recorded projected and recomputed free-only commands on the same onset state."""

import argparse
from collections import Counter, deque
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from controllers.arm_reference_tracker import ArmReferenceTracker
from controllers.deadline_arm_filter import DeadlineArmFilter
from controllers.discrete_arm_filter import ArmFilterConfig
from experiments.round_object_step_replay import MatchedStepReplay, STATE


CONTROL_TOLERANCE_RAD = 1.e-9


class ReplaySnapshotTracker(DeadlineArmFilter):
    """Capture online filter input/output outside DeadlineArmFilter.command's timer."""

    def __init__(self, model, observer, enabled, **kwargs):
        super().__init__(model, observer, enabled, **kwargs)
        self.command_frames = deque(maxlen=2)
        self.state_size = mujoco.mj_stateSize(model, STATE)

    def command(self, data, plan, t):
        if self.touched:
            return super().command(data, plan, t)
        if self.base_acceleration is not None:
            raise ValueError('This command replay is defined for fixed-arm trials')
        state = np.empty(self.state_size)
        mujoco.mj_getState(self.model, data, state, STATE)
        estimate = self.observer.estimate
        observation = None if estimate is None else estimate.at(t)
        reference = [joint.copy() for joint in plan.reference(t)]
        prior_torque = None if self.last_torque is None else self.last_torque.copy()

        super().command(data, plan, t)

        projected = self.enabled and self.last_near_t is not None and abs(self.last_near_t - t) <= 1.e-8
        rotation = None
        if projected:
            observed_ball = self.robot_with_estimate.joint('flight')
            rotation = [observed_ball.qpos[3:].copy(), observed_ball.qvel[3:].copy()]
        self.command_frames.append(dict(step_start_s=float(t), robot_proxy_state=state,
            reference=reference, observed_translation=observation,
            observed_rotation=rotation, filter_config=self.config, controller_mode=self.mode, prior_torque=prior_torque,
            fast=self.fast, refine=self.refine, checked_handover=self.checked_handover,
            preview_enabled=self.enabled, preview_attempted=bool(projected),
            issued_arm_ctrl=data.ctrl[self.ids], deadline_missed=bool(self.last_missed)))

    def archived_commands(self):
        commands = []
        for frame in self.command_frames:
            vectors = {key: None if frame[key] is None else [value.tolist() for value in frame[key]]
                       for key in ('reference', 'observed_translation', 'observed_rotation')}
            commands.append(dict(frame, **vectors, robot_proxy_state=frame['robot_proxy_state'].tolist(),
                                 issued_arm_ctrl=frame['issued_arm_ctrl'].tolist(),
                                 prior_torque=None if frame['prior_torque'] is None else frame['prior_torque'].tolist(),
                                 filter_config=asdict(frame['filter_config'])))
        return commands


def _reconstruction_input(model, captured):
    data = mujoco.MjData(model)
    state = np.asarray(captured['robot_proxy_state'], dtype=float)
    if state.shape != (mujoco.mj_stateSize(model, STATE),) or not np.all(np.isfinite(state)):
        raise ValueError('Unexpected controller input state size or values')
    mujoco.mj_setState(model, data, state, STATE)
    mujoco.mj_fwdPosition(model, data)
    mujoco.mj_fwdVelocity(model, data)
    reference = tuple(np.array(value) for value in captured['reference'])
    return data, SimpleNamespace(reference=lambda _: reference)


def _observer(captured):
    translation = captured['observed_translation']
    estimate = None if translation is None else SimpleNamespace(at=lambda _: tuple(map(np.asarray, translation)))
    rotation = captured['observed_rotation']

    def write(view, _):
        flight = view.joint('flight')
        flight.qpos[3:] = rotation[0]
        flight.qvel[3:] = rotation[1]

    preview = None if rotation is None else SimpleNamespace(write=write)
    return SimpleNamespace(estimate=estimate, preview_rotation=preview)


def recompute(model, captured, projected):
    """Run only offline and report any real deadline miss on the alternate filter."""
    data, reference = _reconstruction_input(model, captured)
    tracker = DeadlineArmFilter(model, _observer(captured), projected, fast=captured['fast'], refine=captured['refine'])
    tracker.config = ArmFilterConfig(**captured['filter_config'])
    tracker.mode = captured['controller_mode']
    tracker.checked_handover = captured['checked_handover']
    tracker.last_torque = None if captured['prior_torque'] is None else np.array(captured['prior_torque'])
    tracker.command(data, reference, captured['step_start_s'])
    return data.ctrl[tracker.ids].copy(), tracker.last_missed


def nominal(model, captured):
    data, reference = _reconstruction_input(model, captured)
    tracker = ArmReferenceTracker(model, captured['controller_mode'])
    tracker.command(data, reference, captured['step_start_s'])
    return data.ctrl[tracker.ids].copy()


class CommandReplay:
    def __init__(self, shape):
        self.fixture = MatchedStepReplay(shape)
        self.ids = [self.fixture.contact.actuator(f'act{i}').id for i in range(1, 8)]

    def _step(self, model, data, state, command):
        mujoco.mj_setState(model, data, state, STATE)
        dofs = self.fixture.dofs
        before = data.qvel[dofs]
        data.ctrl[self.ids] = command
        mujoco.mj_step(model, data)
        return ((data.qvel[dofs] - before) / model.opt.timestep).tolist()

    def replay(self, physical, captured):
        actual = self.fixture.replay(physical)
        result = dict(step_from_onset=physical['step_from_onset'], actual=actual)
        if actual['status'] != 'matched':
            return dict(result, status=actual['status'])
        if captured is None or abs(captured['step_start_s'] - physical['step_start_s']) > 1.e-8:
            return dict(result, status='missing_controller_snapshot')
        if captured['deadline_missed'] or not captured['preview_attempted']:
            reason = 'actual_deadline_missed' if captured['deadline_missed'] else 'actual_preview_inactive'
            return dict(result, status=reason)

        fixture = self.fixture
        model = fixture.contact
        plant_state = np.asarray(physical['state'], dtype=float)
        mujoco.mj_setState(model, fixture.contact_data, plant_state, STATE)
        issued = np.asarray(captured['issued_arm_ctrl'])
        if not np.array_equal(issued, fixture.contact_data.ctrl[self.ids]):
            return dict(result, status='issued_ctrl_does_not_match_plant_state')
        reconstructed, projected_late = recompute(model, captured, captured['preview_enabled'])
        free_only, free_late = recompute(model, captured, False)
        original = nominal(model, captured)
        result.update(projected_reconstruction_error_rad=float(np.max(np.abs(reconstructed - issued))),
                      projected_reconstruction_deadline_missed=bool(projected_late),
                      free_recomputation_deadline_missed=bool(free_late),
                      issued_arm_ctrl=issued.tolist(), raw_nominal_ctrl=original.tolist(),
                      recomputed_free_ctrl=free_only.tolist())
        for label, ctrl in (('raw_nominal', original), ('free_only', free_only)):
            result[label] = dict(contact_accel_rad_s2=self._step(model, fixture.contact_data, plant_state, ctrl),
                                 free_accel_rad_s2=self._step(fixture.free, fixture.free_data, plant_state, ctrl))

        if projected_late:
            return dict(result, status='projected_reconstruction_deadline_missed')
        if result['projected_reconstruction_error_rad'] > CONTROL_TOLERANCE_RAD:
            return dict(result, status='projected_ctrl_mismatch')
        if free_late:
            return dict(result, status='free_recomputation_deadline_missed')
        return dict(result, status='supported')


def summarize(rows):
    summary = []
    for shape in dict.fromkeys(row['object'] for row in rows):
        for offset in (-1, 0):
            selected = [step for row in rows if row['object'] == shape for step in row['steps']
                        if step['step_from_onset'] == offset]
            supported = [step for step in selected if step['status'] == 'supported']
            row = dict(object=shape, step_from_onset=offset, snapshots=len(selected), supported=len(supported),
                       statuses=dict(Counter(step['status'] for step in selected)))
            for label in ('actual', 'raw_nominal', 'free_only'):
                acceleration = np.array([step[label]['contact_accel_rad_s2'] for step in supported]).reshape(-1, 7)
                row[f'{label}_under_contact'] = dict(j6_over=int(np.sum(np.abs(acceleration[:, 5]) > 4.)),
                    any_joint_over=int(np.sum(np.max(np.abs(acceleration), axis=1) > 4.)))
            summary.append(row)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.input.read_text(encoding='utf-8'))
    if not source.get('complete') or not source.get('settings', {}).get('preview_command_state'):
        parser.error('Use a complete round-object report recorded with --preview-command-state')
    fixtures = {shape: CommandReplay(shape) for shape in source['settings']['shapes']}
    rows = []
    for trial in source['rows']:
        commands = {capture['step_start_s']: capture for capture in trial['preview_command_state'] or ()}
        replay = fixtures[trial['object']]
        steps = [replay.replay(physical, commands.get(physical['step_start_s']))
                 for physical in trial['contact_replay_state'] or ()]
        rows.append(dict(object=trial['object'], mode=trial['mode'], seed=trial['seed'], scenario=trial['scenario'],
                         held=trial['held'], qualified=trial['qualified'], steps=steps))
    output = dict(source_settings=source['settings'], summary=summarize(rows), rows=rows)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
