"""Audit object collision on matched first-contact integration steps."""

import argparse
from collections import deque
import json
from pathlib import Path

import mujoco
import numpy as np

from scene_setup.round_objects import build_round_scene


STATE = mujoco.mjtState.mjSTATE_INTEGRATION
REPLAY_TOLERANCE_RAD_S2 = 1.e-8


class OnsetStepCapture:
    """Keep the issued control and complete state on two adjacent physics steps."""

    def __init__(self, model):
        self.state_size = mujoco.mj_stateSize(model, STATE)
        self.frames = deque(maxlen=2)
        self.result = None

    def remember(self, model, data):
        if self.result is not None:
            return
        state = np.empty(self.state_size)
        mujoco.mj_getState(model, data, state, STATE)
        self.frames.append(dict(step_start_s=float(data.time), state=state))

    def record(self, model, data, info, tracker):
        if self.result is not None or not self.frames:
            return
        frame = self.frames[-1]
        stamp = frame['step_start_s']
        if abs(data.time - model.opt.timestep - stamp) > 1.e-8:
            raise ValueError('Replay capture does not match the completed physical step')
        brake = info['braking_start_s']
        frame.update(after_arm_vel_rad_s=data.qvel[tracker.dofs].tolist(),
                     command_deadline_missed=bool(tracker.last_missed),
                     contact_preview_attempted=(tracker.enabled and tracker.last_near_t is not None
                                                and abs(tracker.last_near_t - stamp) <= 1.e-8),
                     braking_active=brake is not None and brake <= stamp + 1.e-8,
                     braking_reason=info.get('braking_reason'))
        onset = info['first_contact_s']
        if onset is None:
            return
        if abs(stamp - onset) > 1.e-8:
            raise ValueError('Replay capture does not match tactile onset')
        self.result = [dict(item, state=item['state'].tolist(),
                            step_from_onset=round((item['step_start_s'] - onset) / model.opt.timestep))
                       for item in self.frames]


class MatchedStepReplay:
    def __init__(self, shape):
        self.contact = build_round_scene(shape)
        self.free = build_round_scene(shape)
        self.contact_data = mujoco.MjData(self.contact)
        self.free_data = mujoco.MjData(self.free)
        self.projectile = self.contact.geom('projectile').id
        self.free.geom_contype[self.projectile] = 0
        self.free.geom_conaffinity[self.projectile] = 0
        self.hand = {g for g, b in enumerate(self.contact.geom_bodyid) if self.contact.body(b).name.startswith('hand/')}
        self.dofs = [self.contact.joint(f'joint{i}').dofadr[0] for i in range(1, 8)]
        self.state_size = mujoco.mj_stateSize(self.contact, STATE)

    def replay(self, record):
        """Hold initial state and issued command constant while changing collision."""
        state = np.asarray(record['state'])
        if state.shape != (self.state_size,) or not np.all(np.isfinite(state)):
            raise ValueError('Unexpected saved integration state')
        contact_data = self.contact_data
        mujoco.mj_setState(self.contact, contact_data, state, STATE)
        before = contact_data.qvel[self.dofs]
        mujoco.mj_step(self.contact, contact_data)
        step = self.contact.opt.timestep
        replayed = (contact_data.qvel[self.dofs] - before) / step
        observed = (np.asarray(record['after_arm_vel_rad_s']) - before) / step
        error = float(np.max(np.abs(replayed - observed)))
        metadata = {key: value for key, value in record.items() if key not in ('state', 'after_arm_vel_rad_s')}
        result = dict(metadata, replay_error_rad_s2=error)
        if error > REPLAY_TOLERANCE_RAD_S2:
            return dict(result, status='step_mismatch')
        object_contacts = [(c.geom2 if c.geom1 == self.projectile else c.geom1, c.dist <= 0. or c.efc_address >= 0)
                           for c in contact_data.contact if self.projectile in (c.geom1, c.geom2)]
        if any(active and geom not in self.hand for geom, active in object_contacts):
            return dict(result, status='non_hand_object_contact')
        if record['step_from_onset'] == 0 and not any(geom in self.hand for geom, _ in object_contacts):
            return dict(result, status='onset_contact_missing')
        free_data = self.free_data
        mujoco.mj_setState(self.free, free_data, state, STATE)
        mujoco.mj_step(self.free, free_data)
        if any(self.projectile in (c.geom1, c.geom2) for c in free_data.contact):
            raise ValueError('The free replay still contains a projectile collision')
        removed = (free_data.qvel[self.dofs] - before) / step
        return dict(result, status='matched', contact_accel_rad_s2=replayed.tolist(),
                    free_accel_rad_s2=removed.tolist(),
                    active_hand_contact=any(active and geom in self.hand for geom, active in object_contacts))


def summarize(rows):
    summary = []
    for shape, mode in dict.fromkeys((row['object'], row['mode']) for row in rows):
        group = [row for row in rows if (row['object'], row['mode']) == (shape, mode)]
        for offset in (-1, 0):
            steps = [step for row in group for step in row['steps'] if step['step_from_onset'] == offset]
            matched = [step for step in steps if step['status'] == 'matched']
            all_contact = np.asarray([step['contact_accel_rad_s2'] for step in matched]).reshape(-1, 7)
            all_free = np.asarray([step['free_accel_rad_s2'] for step in matched]).reshape(-1, 7)
            contact, free = all_contact[:, 5], all_free[:, 5]
            contact_over = np.max(np.abs(all_contact), axis=1) > 4.
            free_over = np.max(np.abs(all_free), axis=1) > 4.
            summary.append(dict(object=shape, mode=mode, step_from_onset=offset, trials=len(group),
                                snapshots=len(steps), matched=len(matched),
                                statuses={status: sum(step['status'] == status for step in steps)
                                          for status in dict.fromkeys(step['status'] for step in steps)},
                                contact_only_j6_over=int(np.sum((np.abs(contact) > 4.) & (np.abs(free) <= 4.))),
                                free_only_j6_over=int(np.sum((np.abs(free) > 4.) & (np.abs(contact) <= 4.))),
                                both_j6_over=int(np.sum((np.abs(contact) > 4.) & (np.abs(free) > 4.))),
                                contact_only_any_joint_over=int(np.sum(contact_over & ~free_over)),
                                free_only_any_joint_over=int(np.sum(free_over & ~contact_over)),
                                both_any_joint_over=int(np.sum(contact_over & free_over)),
                                median_signed_contact_effect=float(np.median(contact - free)) if matched else None,
                                median_absolute_contact_effect=float(np.median(np.abs(contact) - np.abs(free)))
                                if matched else None))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.input.read_text(encoding='utf-8'))
    if not source.get('complete') or not source.get('settings', {}).get('contact_replay_state'):
        parser.error('Use a complete round-object report recorded with --contact-replay-state')
    fixtures = {shape: MatchedStepReplay(shape) for shape in source['settings']['shapes']}
    rows = [dict(object=row['object'], mode=row['mode'], seed=row['seed'], scenario=row['scenario'],
                 attitude=row['attitude'], held=row['held'], qualified=row['qualified'],
                 steps=[fixtures[row['object']].replay(step) for step in row['contact_replay_state'] or ()])
            for row in source['rows']]
    report = dict(source_settings=source['settings'], summary=summarize(rows), rows=rows)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
