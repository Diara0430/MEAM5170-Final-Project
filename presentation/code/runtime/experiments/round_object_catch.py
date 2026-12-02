"""Run paired camera-observed catches of a cylindrical can and a rounded capsule."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from controllers.axial_rotation import AxisTrack
from controllers.box_rotation import as_wxyz
from controllers.catch_approach import CatchApproach
from controllers.sphere_cage import SphereCageClosure
from controllers.wrist_speed_trim import WristSpeedTrim
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from experiments.rolling_reach import compare
from experiments.rolling_success import StudyTrack
from experiments.round_object_contact_audit import RoundContactAudit
from experiments.round_object_step_replay import OnsetStepCapture
from experiments.round_preview_command_replay import ReplaySnapshotTracker
from scene_setup.round_objects import ROUND_OBJECTS, build_round_scene


ATTITUDES = (('end_on', 10.), ('oblique', 45.), ('side_on', 80.))
MODES = ('center', 'pose', 'aperture', 'offset', 'geometry', 'wrist_trim', 'wrist_trim_shadow')
SEED_SETS = {'contact-dev': (11621, 11622), 'contact-confirm': tuple(range(11631, 11637)),
             'wrist-dev': (11641, 11642), 'wrist-confirm': tuple(range(11651, 11657)),
             'onset-dev': (11661, 11662), 'preview-dev': (11671, 11672),
             'preview-confirm': tuple(range(11681, 11687))}


class RoundObserver(StudyTrack):
    def __init__(self, *args, seed, case, profile, use_axis, **kwargs):
        super().__init__(*args, seed=seed, case=case, profile=profile, **kwargs)
        rng = np.random.default_rng(np.random.SeedSequence([seed, case, 985]))
        self.rotation_track = AxisTrack(rng, self.latency_s, 1. if profile == 'normal' else 2.)
        self.preview_rotation = self.rotation_track if use_axis else None


def launch_attitude(seed, case, duration, palm_rotation):
    """Choose orientation at the nominal crossing in the launcher only."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, case, 984]))
    category, center_deg = ATTITUDES[(seed + case) % len(ATTITUDES)]
    angle = np.deg2rad(center_deg + rng.uniform(-6., 6.))
    azimuth = rng.uniform(-np.pi, np.pi)
    tangent = np.cos(azimuth) * palm_rotation[:, 0] + np.sin(azimuth) * palm_rotation[:, 1]
    axis = np.cos(angle) * palm_rotation[:, 2] + np.sin(angle) * tangent
    rotation, _ = Rotation.align_vectors(axis[None, :], [[0., 0., 1.]])
    spin = (0., .8, 1.6, 2.4)[(seed + case) % 4]
    transverse = np.cross(palm_rotation[:, 2], tangent)
    omega = rng.choice((-1., 1.)) * spin * transverse
    launch = Rotation.from_rotvec(-omega * duration) * rotation
    return category, float(np.rad2deg(angle)), as_wxyz(launch), launch.inv().apply(omega)


class SupportAim:
    """Use the leading surface predicted from delayed pose and known dimensions."""

    def __init__(self, shape, track):
        self.shape = shape
        self.track = track
        self.delivered = 0

    def adjust_target(self, point, normal, stamp):
        axis = self.track.at(stamp)
        if axis is None:
            return point
        extent = self.shape.support(axis, normal)
        return point + (extent - .025) * normal

    def choose(self, data, now, first, second, deadline):
        return first

    def applied(self, plan):
        self.delivered += 1

    def summary(self):
        return dict(geometry_delivered_plans=self.delivered)


class RoundAperture(SphereCageClosure):
    """Set the existing thumb/index preshape from the predicted object width."""

    def __init__(self, model, hand, shape, track):
        super().__init__(model, hand)
        self.object_shape = shape
        self.track = track
        self.width_m = None

    def prepare(self, model, data, now, nominal):
        start = self.pre_start if self.pre_start is not None else nominal - self.cage_config.preshape_lead
        if self.width_m is None and now >= start - 1.e-9:
            axis = self.track.at(nominal)
            span = data.site('hand/th_tip').xpos - data.site('hand/tip_2').xpos
            length = np.linalg.norm(span)
            if axis is not None and length > 1.e-6:
                self.width_m = 2. * self.object_shape.support(axis, span / length)
                scale = float(np.clip(1. - 2.5 * (self.width_m - .050), .90, 1.08))
                self.prepose[1:] *= scale
                self.index_goal[1:] *= scale
        super().prepare(model, data, now, nominal)


class AccelerationPhases:
    """Record the joint, time and measured magnitude of each physical phase peak."""

    def __init__(self):
        self.previous = None
        self.peaks = {}
        self.precontact_j6_rad_s = None

    def record(self, model, data, info, tracker):
        current = data.qvel[tracker.dofs]
        previous, self.previous = self.previous, current
        if previous is None:
            return
        timestep = model.opt.timestep
        stamp = float(data.time) - timestep
        contact = info['first_contact_s']
        if contact is None:
            phase = 'flight'
        elif stamp < contact + .020 - 1.e-9:
            phase = 'contact20'
            if self.precontact_j6_rad_s is None:
                self.precontact_j6_rad_s = float(previous[5])
        else:
            phase = 'post_contact20'
        acceleration = np.abs(current - previous) / timestep
        axis = int(np.argmax(acceleration))
        peak = float(acceleration[axis])
        if phase not in self.peaks or peak > self.peaks[phase]['accel_rad_s2']:
            self.peaks[phase] = dict(accel_rad_s2=peak, joint=axis + 1, step_start_s=stamp,
                                     deadline_missed=bool(tracker.last_missed))

    def checked_peaks(self, row):
        maximum = max((peak['accel_rad_s2'] for peak in self.peaks.values()), default=0.)
        if not np.isclose(maximum, row['peak_accel'], rtol=0., atol=1.e-8):
            raise ValueError('Per-phase acceleration audit disagrees with the physical score')
        return self.peaks


def simulate(model, name, seed, case, launch, attitude, mode, *, profile='normal', record_frame=None,
             onset_audit=False, contact_replay_state=False, preview_command_state=False):
    """Use the established delayed-observation MPC with actual shape collisions."""
    if mode not in MODES:
        raise ValueError(f'Unknown round object mode {mode!r}')
    start, velocity = launch
    category, nominal_deg, quat, omega = attitude
    shape = ROUND_OBJECTS[name]
    observer = hand = None
    first_forecast = None
    acceleration_phases = AccelerationPhases()
    contact_audit = RoundContactAudit(model) if onset_audit else None
    step_capture = OnsetStepCapture(model) if contact_replay_state or preview_command_state else None
    command_capture = None

    def sensor(*args, **kwargs):
        nonlocal observer
        observer = RoundObserver(*args, use_axis=mode != 'center', **kwargs)
        return observer

    def hand_factory(model, actuators):
        nonlocal hand
        hand = RoundAperture(model, actuators, shape, observer.rotation_track)
        return hand

    def remember(model, data):
        if contact_audit is not None:
            contact_audit.remember(model, data)
        if step_capture is not None:
            step_capture.remember(model, data)

    def record(model, data, info, sensor, tracker):
        nonlocal first_forecast, command_capture
        acceleration_phases.record(model, data, info, tracker)
        if contact_audit is not None:
            contact_audit.record(model, data, info)
        if step_capture is not None:
            step_capture.record(model, data, info, tracker)
        if preview_command_state and command_capture is None and step_capture.result is not None:
            command_capture = tracker.archived_commands()
        if first_forecast is None and sensor.estimate is not None:
            stamps = [float(t) for t, _ in sensor.frames]
            estimate_s = float(sensor.estimate.time)
            if stamps[0] < 0. or stamps[-1] + sensor.latency_s > estimate_s + 1.e-9:
                raise ValueError('Forecast used a frame before its camera delivery')
            axis_stamps = [float(t) for t, _ in sensor.rotation_track.frames]
            if axis_stamps and axis_stamps[-1] + sensor.latency_s > estimate_s + 1.e-9:
                raise ValueError('Axis forecast used a frame before its camera delivery')
            first_forecast = dict(first_observed_s=stamps[0], last_observed_s=stamps[-1],
                                  forecast_s=estimate_s, forecast_frames=len(stamps),
                                  axis_frames=len(axis_stamps), sensor_latency_s=sensor.latency_s)
        if record_frame is not None:
            record_frame(model, data, info, sensor, tracker)

    options = dict(launch_rotation=(quat, omega), approach=CatchApproach(fraction=.30, tilt=True))
    if contact_audit is not None or step_capture is not None:
        options['pre_step_observer'] = remember
    selector = None
    if mode in ('aperture', 'geometry'):
        options['hand_controller_factory'] = hand_factory
    if mode in ('offset', 'geometry'):
        selector = lambda _, sensor: SupportAim(shape, sensor.rotation_track)
    elif mode in ('wrist_trim', 'wrist_trim_shadow'):
        selector = lambda model, sensor: WristSpeedTrim(model, sensor, shadow=mode == 'wrist_trim_shadow')
    tracker_options = dict(tracker_type=ReplaySnapshotTracker) if preview_command_state else {}
    row = compare(model, seed, case, start, velocity, profile, 'track_reserve', True,
                  record_frame=record, selector_factory=selector, sensor_type=sensor, trial_options=options,
                  **tracker_options)
    applied_s = row['first_application_s']
    if applied_s is not None and (first_forecast is None or applied_s < first_forecast['forecast_s'] + .020 - 1.e-8):
        raise ValueError('Interception command preceded the delivered forecast and planning period')
    if contact_audit is not None:
        row['contact_onset'] = contact_audit.result
    if step_capture is not None:
        row['contact_replay_state'] = step_capture.result
    if preview_command_state:
        row['preview_command_state'] = command_capture
    return dict(row, object=name, mode=mode, attitude=category, nominal_axis_deg=nominal_deg,
                launch_position=start.tolist(), launch_velocity=velocity.tolist(), launch_quat_wxyz=quat.tolist(),
                launch_angular_velocity=omega.tolist(),
                object_width_m=None if hand is None else hand.width_m, camera=first_forecast,
                acceleration_phases=acceleration_phases.checked_peaks(row),
                precontact_j6_rad_s=acceleration_phases.precontact_j6_rad_s)


def run(seeds, cases, shapes, modes, profile, *, onset_audit=False, contact_replay_state=False,
        preview_command_state=False):
    rows = []
    for name in shapes:
        model = build_round_scene(name)
        data = initial(model)
        center = capture_center(data)
        palm = data.body('hand/palm_lower').xmat.reshape(3, 3).copy()
        for seed in seeds:
            for case, start, velocity, duration, *_ in throws(center, model.opt.gravity, seed):
                if case not in cases:
                    continue
                attitude = launch_attitude(seed, case, duration, palm)
                offset = (seed + case) % len(modes)
                for mode in modes[offset:] + modes[:offset]:
                    row = simulate(model, name, seed, case, (start, velocity), attitude, mode, profile=profile,
                                   onset_audit=onset_audit, contact_replay_state=contact_replay_state,
                                   preview_command_state=preview_command_state)
                    rows.append(row)
                    print(name, seed, case, mode, row['contacted'], row['held'], row['qualified'], flush=True)
    return rows


def summarize(rows, shapes, modes):
    metrics = {}
    comparisons = [('pose', mode) for mode in modes if mode not in ('pose', 'center')] if 'pose' in modes else []
    if 'wrist_trim_shadow' in modes and 'wrist_trim' in modes:
        comparisons.append(('wrist_trim_shadow', 'wrist_trim'))
    if len(modes) == 2 and not comparisons:
        comparisons.append(tuple(modes))
    for name in shapes:
        metrics[name] = {}
        by_mode = {}
        for mode in modes:
            subset = [row for row in rows if row['object'] == name and row['mode'] == mode]
            by_mode[mode] = {(row['seed'], row['scenario']): row for row in subset}
            if len(by_mode[mode]) != len(subset):
                raise ValueError('A shape policy contains duplicate flight pairs')
            metrics[name][mode] = dict(trials=len(subset), contacts=sum(row['contacted'] for row in subset),
                                       held=sum(row['held'] for row in subset),
                                       qualified=sum(row['qualified'] for row in subset),
                                       qp_overruns=sum(row['qp_overruns'] for row in subset))
        for baseline, variant in comparisons:
            original, candidate = by_mode[baseline], by_mode[variant]
            if original.keys() != candidate.keys():
                raise ValueError('Shape comparisons require the same flight pairs in both policies')
            if not original:
                continue
            outcomes = {key: (original[key], candidate[key]) for key in original}
            for before, after in outcomes.values():
                if any(before[key] != after[key] for key in ('launch_position', 'launch_velocity',
                                                           'launch_quat_wxyz', 'launch_angular_velocity')):
                    raise ValueError('The paired shape launcher states differ')
            seeds = sorted({seed for seed, _ in outcomes})
            seed_index = {seed: i for i, seed in enumerate(seeds)}
            draw = (np.random.default_rng(2154).integers(len(seeds), size=(10000, len(seeds)))
                    if len(seeds) > 1 else None)
            denominators = np.zeros(len(seeds), dtype=int)
            for seed, _ in outcomes:
                denominators[seed_index[seed]] += 1
            for metric in ('held', 'qualified'):
                by_seed = np.zeros(len(seeds), dtype=int)
                gains = losses = 0
                for (seed, _), (before, after) in outcomes.items():
                    change = int(after[metric]) - int(before[metric])
                    gains += change > 0
                    losses += change < 0
                    by_seed[seed_index[seed]] += change
                interval = None
                if draw is not None:
                    sampled = 100. * by_seed[draw].sum(axis=1) / denominators[draw].sum(axis=1)
                    interval = np.quantile(sampled, [.025, .975]).tolist()
                metrics[name][f'{metric}_{variant}_vs_{baseline}'] = dict(gains=gains, losses=losses,
                    paired_throws=len(outcomes), independent_seeds=len(seeds),
                    difference_percentage_points=100. * (gains - losses) / len(outcomes),
                    episode_bootstrap_95_percentage_points=interval)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument('--seeds', type=int, nargs='+')
    seeds.add_argument('--seed-set', choices=tuple(SEED_SETS))
    parser.add_argument('--cases', type=int, nargs='+', choices=range(8), default=list(range(8)))
    parser.add_argument('--shapes', nargs='+', choices=tuple(ROUND_OBJECTS), default=list(ROUND_OBJECTS))
    parser.add_argument('--modes', nargs='+', choices=MODES, default=['pose', 'geometry'])
    parser.add_argument('--profile', choices=('normal', 'noisy', 'corrected'), default='normal')
    parser.add_argument('--onset-audit', action='store_true', help='record physical contact geometry for offline analysis')
    parser.add_argument('--contact-replay-state', action='store_true', help='save two physical steps for offline replay')
    parser.add_argument('--preview-command-state', action='store_true', help='save controller and physical states for replay')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.seeds is None:
        args.seeds = list(SEED_SETS[args.seed_set]) if args.seed_set else [11601, 11602, 11603]
    if any(len(values) != len(set(values)) for values in (args.seeds, args.cases, args.shapes, args.modes)):
        parser.error('Seeds, cases, shapes and modes must be unique')
    dimensions = {name: dict(diameter_m=2. * ROUND_OBJECTS[name].radius_m, length_m=ROUND_OBJECTS[name].length_m,
                             mass_kg=ROUND_OBJECTS[name].mass_kg) for name in args.shapes}
    sensor_model = 'Simulated noisy and delayed center and unoriented-axis samples; no image pose estimation.'
    settings = dict(seeds=args.seeds, cases=args.cases, shapes=args.shapes, modes=args.modes, profile=args.profile)
    if args.onset_audit:
        settings['onset_audit'] = True
    if args.contact_replay_state or args.preview_command_state:
        settings['contact_replay_state'] = True
    if args.preview_command_state:
        settings['preview_command_state'] = True
    rows, completed = [], []
    if args.output.exists():
        previous = json.loads(args.output.read_text(encoding='utf-8'))
        if previous.get('settings') != settings:
            raise ValueError('The output checkpoint has different shape or launch settings')
        rows, completed = previous['rows'], previous['completed_seeds']
        if completed != args.seeds[:len(completed)]:
            raise ValueError('The output checkpoint has a different completed seed sequence')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds[len(completed):]:
        rows.extend(run([seed], args.cases, args.shapes, args.modes, args.profile, onset_audit=args.onset_audit,
                        contact_replay_state=args.contact_replay_state, preview_command_state=args.preview_command_state))
        completed.append(seed)
        report = dict(objects=dimensions, settings=settings, seeds=args.seeds, cases=args.cases, profile=args.profile,
                      completed_seeds=completed, complete=completed == args.seeds, rows=rows,
                      sensor_model=sensor_model, metrics=summarize(rows, args.shapes, args.modes))
        staging = args.output.with_suffix('.tmp')
        staging.write_text(json.dumps(report, indent=2, allow_nan=False, default=lambda val: val.item()) + '\n',
                           encoding='utf-8')
        staging.replace(args.output)


if __name__ == '__main__':
    main()
