"""Pair anonymous association with a labelled camera-reference in the same two-cart loop."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np

from controllers.anonymous_ball_tracker import AnonymousBallTracker
from experiments.anonymous_two_cart import CAMERA_LATENCY_S, CameraProfile, run_closed_loop
from experiments.dual_burst import CAMERA_PERIOD
from experiments.dual_burst_launches import _on_grid, make_episode as make_mixed
from experiments.dual_burst_validation import GRAVITY, PHYSICS_STEP_S
from experiments.learned_velocity_match import ROOT
from experiments.two_cart_conflict_launches import make_episode as make_conflict
from experiments.two_cart_launches import LANE_Y, make_episode as make_broad
from experiments.two_cart_spacing_validation import END_BUFFER_S, stagger_second_pair


MAIN_COHORT = ((15211, 'split_wave'), (15251, 'broad'), (15212, 'split_wave'),
               (15252, 'broad'), (15213, 'split_wave'), (15253, 'broad'))
MIXED_COHORT = ((15281, 'mixed'), (15282, 'mixed'))
SHORT_COVERAGE_COHORT = tuple((seed, 'short_coverage') for seed in range(15301, 15309))
CAMERA_PROFILES = {'clean': CameraProfile(.001, 0.), 'noisy': CameraProfile(.004, .10)}
MODES = ('anonymous', 'labelled_reference')
EPS = 1.e-8


class LabelledAssociationReference(AnonymousBallTracker):
    """Evaluation-only association with stable source labels for delivered points."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pending_sources = {}
        self._source_tracks = {}

    def record_sources(self, stamp, slots):
        self._pending_sources[stamp] = slots

    def _update(self, stamp, now, points):
        self._expire(stamp)
        self._source_tracks = {source: key for source, key in self._source_tracks.items() if key in self._tracks}
        sources = self._pending_sources.pop(stamp)
        if len(sources) != len(points) or len(set(sources)) != len(points):
            raise ValueError('Reference labels must name distinct delivered camera points')
        order = np.lexsort(points.T[::-1])
        matches = [self._source_tracks.get(sources[index]) for index in order]
        result = self._commit(stamp, now, order, points[order], matches)
        for source, key in zip(sources, result.matches, strict=True):
            if key is not None:
                self._source_tracks[source] = key
        return result


def frozen_episode(seed, family):
    if family == 'split_wave':
        episode = make_conflict(seed, GRAVITY, PHYSICS_STEP_S)
        return stagger_second_pair(episode, np.asarray(GRAVITY), PHYSICS_STEP_S)
    if family == 'broad':
        return make_broad(seed, GRAVITY, PHYSICS_STEP_S)
    if family == 'mixed':
        episode = make_mixed(seed, GRAVITY, PHYSICS_STEP_S, lanes=tuple(LANE_Y), blocks=9, straight=True)
        if not {'flat', 'rising'}.issubset({launch.kind for launch in episode.launches}):
            raise ValueError('Both short-flight families must appear in each mixed tape')
        return episode
    if family == 'short_coverage':
        episode = make_mixed(seed, GRAVITY, PHYSICS_STEP_S, lanes=tuple(LANE_Y), blocks=9, dense_straight=True)
        counts = Counter(launch.kind for launch in episode.launches)
        if counts['arc'] != 9 or sorted((counts['rising'], counts['flat'])) != [4, 5]:
            raise ValueError('Short-flight coverage requires nine arcs and a balanced nine short flights per tape')
        return episode
    raise ValueError(f'Unknown launch family {family!r}')


def geometry(episode):
    group_sizes = Counter(launch.group for launch in episode.launches)
    rows = []
    for launch in episode.launches:
        heading = abs(launch.heading_deg)
        height = launch.target[2]
        incoming = np.asarray(launch.velocity) + (launch.target_s - launch.launch_s) * np.asarray(GRAVITY)
        rows.append(dict(id=launch.index, family=launch.kind, group=launch.group, launches_in_burst=group_sizes[launch.group],
                         launch_s=launch.launch_s, nominal_s=launch.target_s,
                         bearing='front' if heading <= 45. else 'rear' if heading >= 135. else 'side',
                         heading_deg=launch.heading_deg, nominal_point_m=launch.target,
                         nominal_horizontal_speed_m_s=float(np.linalg.norm(incoming[:2])),
                         nominal_vertical_speed_m_s=float(incoming[2]),
                         height='low' if height < .82 else 'high' if height >= .95 else 'middle',
                         span='outer' if abs(launch.target[1]) >= .95 else 'inner'))
    return rows


def stage_by_cutoff(sample, stage):
    first = sample[stage]
    return first is not None and first <= sample['nominal_or_first_touch_s'] + EPS


def has_unfinished_assignment(trial):
    return any(row['arm'] is not None and abs(row['end_s'] - trial['duration_s']) < EPS for row in trial['tracks'])


def audit_trials(trials, shots):
    expected = [row['id'] for row in shots]
    expected_ids = set(expected)
    for mode, trial in trials.items():
        if has_unfinished_assignment(trial):
            raise ValueError('A paired catch did not complete before the common horizon')
        if [item['id'] for item in trial['exposure']] != expected:
            raise ValueError('Trials must include every original launch exactly once in the same order')
        if (mode == 'labelled_reference' and
                (trial['mixed_camera_tracks'] or trial['mixed_assignments'] or
                 any(event['result'] == 'mixed_camera_identity' for event in trial['identity_audit']))):
            raise ValueError('A labelled camera track cannot mix different sources')
        if trial['identity_confirmed_qualified'] != sum(row['identity_confirmed_qualified'] for row in trial['exposure']):
            raise ValueError('Ball-level exposure and track-level qualification totals disagree')
        if not 0 <= trial['identity_confirmed_qualified'] <= trial['qualified'] <= trial['held'] <= len(expected):
            raise ValueError('Inconsistent physical and identity-qualified catch counts')
        last_capture, last_available = -np.inf, -np.inf
        for frame in trial['camera_timeline']:
            ids_in_frame = frame['launch_ids']
            local = [key for key in frame['local_ids'] if key is not None]
            if (not expected_ids.issuperset(ids_in_frame) or len(set(ids_in_frame)) != len(ids_in_frame)
                    or len(set(local)) != len(local)):
                raise ValueError('Frame association requires a one-to-one mapping')
            capture, available = frame['captured_s'], frame['available_s']
            if capture <= last_capture or available < last_available or available + EPS < capture + CAMERA_LATENCY_S:
                raise ValueError('Camera captures must arrive in order and only after latency')
            last_capture, last_available = capture, available
    if trials['anonymous']['duration_s'] != trials['labelled_reference']['duration_s']:
        raise ValueError('Paired runs must use exactly the same duration')


def summary(pairs):
    rows = []
    duration = {profile: 0. for profile in CAMERA_PROFILES}
    mode_totals = {profile: {mode: Counter() for mode in MODES} for profile in CAMERA_PROFILES}
    for pair in pairs:
        mode_a, mode_b = (pair['trials'][mode] for mode in MODES)
        duration[pair['profile']] += mode_a['duration_s']
        for mode, trial in zip(MODES, (mode_a, mode_b), strict=True):
            counts = mode_totals[pair['profile']][mode]
            counts['physical_held'] += trial['held']
            counts['physical_qualified'] += trial['qualified']
            counts['arm_collision_steps'] += trial['arm_collision_steps']
            counts['cart_collision_steps'] += trial['cart_collision_steps']
            counts['tactile_binding_rejections'] += len(trial['declined_tactile_bindings'])
            counts['wrong_projectile_bindings'] += sum(event['result'] == 'wrong_projectile' for event in trial['identity_audit'])
            counts['mixed_identity_bindings'] += sum(event['result'] == 'mixed_camera_identity' for event in trial['identity_audit'])
            counts['mixed_assignments'] += trial['mixed_assignments']
        for shot, a, b in zip(pair['geometry'], mode_a['exposure'], mode_b['exposure'], strict=True):
            observed_a = a['pre_nominal_delivered'] >= 4
            observed_b = b['pre_nominal_delivered'] >= 4
            exposure = 'both_four_frames' if observed_a and observed_b else ('one_four_frames' if observed_a or observed_b else 'neither_four_frames')
            rows.append((dict(profile=pair['profile'], cohort=pair['cohort'], exposure=exposure, **shot), a, b))

    def breakdown(group):
        result = dict(launches=len(group), anonymous_only_qualified=0, reference_only_qualified=0)
        for index, mode in enumerate(MODES, start=1):
            selections = [row[index] for row in group]
            result[mode] = dict(four_frames=sum(item['pre_nominal_delivered'] >= 4 for item in selections),
                                forecast=sum(stage_by_cutoff(item, 'forecast_s') for item in selections),
                                admitted=sum(stage_by_cutoff(item, 'first_admission_s') for item in selections),
                                assigned=sum(stage_by_cutoff(item, 'first_assignment_s') for item in selections),
                                physically_touched=sum(item['first_touch_s'] is not None for item in selections),
                                identity_confirmed_held=sum(item['identity_confirmed_held'] for item in selections),
                                identity_confirmed_qualified=sum(item['identity_confirmed_qualified'] for item in selections))
        for _, a, b in group:
            a_ok, b_ok = a['identity_confirmed_qualified'], b['identity_confirmed_qualified']
            result['anonymous_only_qualified'] += a_ok and not b_ok
            result['reference_only_qualified'] += b_ok and not a_ok
        return result

    results = {}
    for profile, elapsed in duration.items():
        if not elapsed:
            continue
        matching = [row for row in rows if row[0]['profile'] == profile]
        overall = breakdown(matching)
        for mode in MODES:
            overall[mode].update(mode_totals[profile][mode])
            overall[mode]['identity_confirmed_qualified_per_minute'] = 60. * overall[mode]['identity_confirmed_qualified'] / elapsed
        tapes = [pair for pair in pairs if pair['profile'] == profile]
        differences = np.array([pair['trials']['anonymous']['identity_confirmed_qualified'] -
                                pair['trials']['labelled_reference']['identity_confirmed_qualified'] for pair in tapes])
        tape_times = np.array([pair['trials']['anonymous']['duration_s'] for pair in tapes])
        interval = None
        if len(tapes) > 1:
            resampled = np.random.default_rng(351).integers(len(tapes), size=(10000, len(tapes)))
            rate = 60. * differences[resampled].sum(axis=1) / tape_times[resampled].sum(axis=1)
            interval = np.quantile(rate, [.025, .975]).tolist()
        overall['paired_identity_qualified'] = dict(net=int(differences.sum()), independent_tapes=len(tapes),
            delta_per_minute=60. * float(differences.sum()) / elapsed, tape_bootstrap_95_per_minute=interval)
        results[profile] = dict(duration_s_per_mode=elapsed, **overall)
        for field in ('cohort', 'family', 'bearing', 'height', 'span', 'launches_in_burst', 'exposure'):
            results[profile][f'by_{field}'] = {
                str(value): breakdown([row for row in matching if row[0][field] == value])
                for value in sorted({row[0][field] for row in matching})}
    return results


def validate(output, cohort, profiles, limit):
    tapes = [(frozen_episode(seed, family), family) for seed, family in cohort]
    plan = [(episode, family, name) for episode, family in tapes for name in profiles]
    settings = dict(camera_period_s=CAMERA_PERIOD, camera_latency_s=CAMERA_LATENCY_S,
                    camera_profiles={name: asdict(CAMERA_PROFILES[name]) for name in profiles},
                    cohort=[list(item) for item in cohort], clutter=False,
                    differences='Reference associations use per-point source labels at delivery; ordinary controller sees only points.',
                    exposure='Four delivered frames and event stages by the earlier of nominal intercept or physical first touch.',
                    shared_draws='Identical noise, dropout and ordering draws per camera tick and hidden slot, independent of visibility.')
    report = json.loads(output.read_text(encoding='utf-8')) if output.exists() else dict(settings=settings, pairs=[])
    if report['settings'] != settings:
        raise ValueError('Checkpoint settings do not match this frozen plan')
    start = len(report['pairs'])
    prefix = [(item['seed'], item['cohort'], item['profile']) for item in report['pairs']]
    if prefix != [(episode.seed, family, name) for episode, family, name in plan[:start]]:
        raise ValueError('Checkpoint trials do not match the frozen seed/profile order')

    stop = len(plan) if limit is None else start + limit
    for index, (episode, family, profile) in enumerate(plan[start:stop], start):
        shots = geometry(episode)
        tape_index, profile_index = divmod(index, len(profiles))
        order = MODES if (tape_index + profile_index) % 2 == 0 else MODES[::-1]
        print(f'{index + 1}/{len(plan)} seed={episode.seed} family={family} profile={profile} sequence={order}', flush=True)
        trials = {}
        for end_buffer in (0., END_BUFFER_S):
            longer = replace(episode, duration_s=_on_grid(episode.duration_s + end_buffer, PHYSICS_STEP_S))
            for mode in order:
                reference = LabelledAssociationReference if mode == 'labelled_reference' else None
                trials[mode] = run_closed_loop(longer, camera_profile=CAMERA_PROFILES[profile],
                                              association_reference_factory=reference, full_audit=True)
            if not any(has_unfinished_assignment(trial) for trial in trials.values()):
                break
            if end_buffer == 0.:
                print('Replaying both policies to complete the final assigned catch', flush=True)
        audit_trials(trials, shots)
        report['pairs'].append(dict(seed=episode.seed, cohort=family, profile=profile,
                                    order=order, geometry=shots, trials=trials))
        report['summary'] = summary(report['pairs'])
        report['complete'] = len(report['pairs']) == len(plan)
        temporary = output.with_suffix(output.suffix + '.tmp')
        temporary.write_text(json.dumps(report, allow_nan=False), encoding='utf-8')
        temporary.replace(output)
        print({mode: trials[mode]['identity_confirmed_qualified'] for mode in MODES}, flush=True)
    print(f'{len(report["pairs"])}/{len(plan)} paired episodes complete at {output}', flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--cohort', choices=('main', 'mixed', 'all', 'short-coverage'), default='all')
    parser.add_argument('--profile', choices=('clean', 'noisy', 'both'), default='both')
    parser.add_argument('--pairs-this-run', type=int)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    if args.pairs_this_run is not None and args.pairs_this_run < 1:
        parser.error('--pairs-this-run must be positive')
    cohorts = {'main': MAIN_COHORT, 'mixed': MIXED_COHORT, 'all': MAIN_COHORT + MIXED_COHORT,
               'short-coverage': SHORT_COVERAGE_COHORT}
    cohort = cohorts[args.cohort]
    profiles = tuple(CAMERA_PROFILES) if args.profile == 'both' else (args.profile,)
    if args.plan_only:
        for seed, family in cohort:
            episode = frozen_episode(seed, family)
            print(seed, family, f'{episode.duration_s:.3f}s', dict(Counter(launch.kind for launch in episode.launches)), profiles)
        return
    default = 'anonymous_two_cart_short_coverage_validation.json' if args.cohort == 'short-coverage' else 'anonymous_two_cart_validation.json'
    validate(args.output or ROOT / default, cohort, profiles, args.pairs_this_run)


if __name__ == '__main__':
    main()
