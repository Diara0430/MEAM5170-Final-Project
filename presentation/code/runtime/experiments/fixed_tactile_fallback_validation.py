"""Pair stock fixed-arm catches with and without an observed tactile admission."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

from controllers.observed_tactile_fallback import ObservedTactileFallback
from experiments.single_arm_paired_validation import fresh_tape, run_policy, summarize


SEED_SETS = {'dev': tuple(range(13541, 13549)), 'confirm': tuple(range(13561, 13569))}
SPEED_SCALES = (1.30, 1.40, 1.55, 1.65)
POLICIES = ('shadow', 'tactile')


def admission_summary(episodes):
    result = {}
    for policy in POLICIES:
        rows = [row for episode in episodes for row in episode[policy]['rows']]
        decisions = [row['tactile_fallback'] for row in rows if row['tactile_fallback'] is not None]
        admissions = [row for row in rows if row['tactile_fallback'] and row['tactile_fallback']['applied']]
        result[policy] = dict(active_mpc_held=sum(row['active_mpc_held'] for row in rows),
                              active_mpc_qualified=sum(row['active_mpc_qualified'] for row in rows),
                              unplanned_touch_decisions=len(decisions), eligible=sum(row['eligible'] for row in decisions),
                              applied=len(admissions), tactile_held=sum(row['held'] for row in admissions),
                              tactile_qualified=sum(row['qualified'] for row in admissions),
                              gate_reasons=dict(Counter(row['reason'] for row in decisions)))
    matched = []
    for episode in episodes:
        for a, b in zip(episode['shadow']['rows'], episode['tactile']['rows']):
            shadow, active = a['tactile_fallback'], b['tactile_fallback']
            if (shadow and active and shadow['pre_gate_state_sha256'] == active['pre_gate_state_sha256']
                    and shadow['delivered_track_sha256'] == active['delivered_track_sha256']):
                matched.append((a, b))
    result['matched_gate'] = dict(pairs=len(matched), eligible=sum(a['tactile_fallback']['eligible'] for a, _ in matched),
                                  applied=sum(b['tactile_fallback']['applied'] for _, b in matched),
                                  tactile_held=sum(b['held'] for _, b in matched),
                                  tactile_qualified=sum(b['qualified'] for _, b in matched))
    return result


def verify_admissions(rows, enabled):
    for row in rows:
        event = row['tactile_fallback']
        if event is None:
            continue
        if event['plans_at_decision'] or not event['arm_reference_unchanged']:
            raise ValueError('Tactile fallback changed the recorded arm work')
        if event['applied'] != (enabled and event['eligible']):
            raise ValueError('Unexpected tactile policy activation')
        if event['applied']:
            if row['plan_s'] is not None or row['plans'] or row['active_mpc_qualified']:
                raise ValueError('A hand-only admission was reported as an active MPC catch')
            if row['close_s'] != event['decision_s']:
                raise ValueError('The admitted hand-only motion did not start as logged')


def validate(seed_set, output, episodes_this_run=None):
    seeds = SEED_SETS[seed_set]
    settings = dict(seeds=list(seeds), front_speed_scales=list(SPEED_SCALES),
                    maximum_distance_m=ObservedTactileFallback.maximum_distance_m,
                    minimum_inward_speed_m_s=ObservedTactileFallback.minimum_inward_speed_m_s,
                    minimum_delivered_frames=ObservedTactileFallback.minimum_frames)
    episodes = []
    if output.exists():
        previous = json.loads(output.read_text(encoding='utf-8'))
        if previous['settings'] != settings:
            raise ValueError('Checkpoint has nonmatching tactile conditions')
        episodes = previous['episodes']
        if tuple(item['seed'] for item in episodes) != seeds[:len(episodes)]:
            raise ValueError('Checkpoint does not match the requested seed order')
    last = len(seeds) if episodes_this_run is None else min(len(seeds), len(episodes) + episodes_this_run)
    for i in range(len(episodes), last):
        seed = seeds[i]
        tape, groups = fresh_tape('fixed', seed, fixed_family='front', front_speed_scale=SPEED_SCALES[i % len(SPEED_SCALES)])
        order = POLICIES if i % 2 == 0 else POLICIES[::-1]
        episode = dict(seed=seed, groups=groups, launcher=tape, run_order=order)
        for policy in order:
            enabled = policy == 'tactile'
            episode[policy] = run_policy('fixed', seed, tape, 'base', fixed_keep_previous=True,
                                         observed_tactile_fallback=ObservedTactileFallback(enabled))
            rows = episode[policy]['rows']
            verify_admissions(rows, enabled)
            print(seed, policy, len(rows), sum(row['held'] for row in rows),
                  sum(row['qualified'] for row in rows), flush=True)
        episodes.append(episode)
        report = dict(settings=settings, episodes=episodes, complete=len(episodes) == len(seeds),
                      admissions=admission_summary(episodes), **summarize(episodes, 'tactile', 'fixed', baseline='shadow'))
        staging = output.with_name(f'{output.name}.{os.getpid()}.tmp')
        staging.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        staging.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed-set', choices=tuple(SEED_SETS), default='dev')
    parser.add_argument('--episodes-this-run', type=int)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.episodes_this_run is not None and args.episodes_this_run < 1:
        parser.error('--episodes-this-run must be positive')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    validate(args.seed_set, args.output, args.episodes_this_run)


if __name__ == '__main__':
    main()
