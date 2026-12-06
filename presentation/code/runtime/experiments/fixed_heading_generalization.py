"""Pair stock and combined fixed-arm catching across wider frontal azimuths."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments.fixed_grasp_factorial import counts, experiment
from experiments.fixed_preshape_tactile_confirmation import PERIOD_S
from experiments.fixed_tactile_fallback_validation import SPEED_SCALES
from experiments.learned_velocity_match import ROOT
from experiments.single_arm_evidence_audit import cluster_interval, rows_pair, scores
from experiments.single_arm_paired_validation import fresh_tape
from experiments.two_cart_early_recovery import write_checkpoint


SEEDS = tuple(range(16211, 16227))
MODES = ('original', 'both')
ANGLE_BANDS = ((0, 12), (18, 28), (35, 45))


def angle_band(heading):
    for lo, hi in ANGLE_BANDS:
        if lo <= abs(heading) <= hi:
            return f'{lo}-{hi}'
    raise ValueError('Frontal azimuth escaped its scheduled band')


def plan(index, *, seeds=SEEDS):
    seed = seeds[index]
    block, speed_index = divmod(index, len(SPEED_SCALES))
    scale = SPEED_SCALES[speed_index]
    order = MODES if (block + speed_index) % 2 == 0 else MODES[::-1]
    original, groups = fresh_tape('fixed', seed, fixed_family='front', front_speed_scale=scale)
    streams = np.random.SeedSequence([seed, 162]).spawn(3)
    angles, templates, positions = [np.random.default_rng(stream) for stream in streams]
    headings = [float(side * angles.uniform(lo, hi)) for lo, hi in ANGLE_BANDS for side in (-1, 1)]
    tape = []
    for template, position in zip(templates.permutation(len(original)), positions.permutation(len(headings)), strict=True):
        kind, (_, *parameters) = original[template]
        tape.append([kind, [headings[position], *map(float, parameters)]])
    if Counter((angle_band(spec[0]), spec[0] > 0) for _, spec in tape) != {
            (f'{lo}-{hi}', positive): 1 for lo, hi in ANGLE_BANDS for positive in (False, True)}:
        raise ValueError('A tape lost one side of a heading band')
    if Counter(tuple(spec[1:]) for _, spec in tape) != Counter(tuple(spec[1:]) for _, spec in original):
        raise ValueError('The azimuth intervention changed a non-heading launcher parameter')
    return dict(seed=seed, block=block, scale=scale, launcher=tape, groups=groups, order=list(order))


def summarize_group(episodes, *, band=None):
    blocks = []
    for episode in episodes:
        rows = (episode['trials'][mode]['rows'] for mode in MODES)
        pairs = rows_pair(*rows, len(episode['launcher']))
        blocks.append([pair for pair, (_, spec) in zip(pairs, episode['launcher'], strict=True)
                       if band is None or angle_band(spec[0]) == band])
    all_pairs = [pair for block in blocks for pair in block]
    result = scores(all_pairs)
    scheduled = len(all_pairs)
    result['scheduled'] = scheduled
    result['policies'] = {mode: dict(counts([pair[i] for pair in all_pairs if pair[i] is not None], scheduled))
                          for i, mode in enumerate(MODES)}
    for outcome in ('held', 'qualified'):
        def delta(block):
            return sum(int(bool(right and right[outcome])) - int(bool(left and left[outcome]))
                       for left, right in block)

        result[outcome].update(
            difference_pp=100. * delta(all_pairs) / scheduled,
            paired_seed_bootstrap_95_pp=cluster_interval(blocks, lambda block: 100. * delta(block), len))
    return result


def summarize(episodes):
    return dict(
        totals=summarize_group(episodes),
        by_absolute_heading_deg={f'{lo}-{hi}': summarize_group(episodes, band=f'{lo}-{hi}') for lo, hi in ANGLE_BANDS},
        by_speed_scale={str(scale): summarize_group([ep for ep in episodes if ep['scale'] == scale])
                        for scale in SPEED_SCALES if any(ep['scale'] == scale for ep in episodes)},
        cadence_stops={mode: sum(ep['trials'][mode]['cadence_failure'] is not None for ep in episodes) for mode in MODES},
        completed_pairs=len(episodes))


def validate(output, limit):
    layout = [plan(index) for index in range(len(SEEDS))]
    settings = dict(seeds=list(SEEDS), policies=list(MODES), cadence_s=PERIOD_S, shots_per_tape=6,
                    angle_bands_deg=[list(band) for band in ANGLE_BANDS], speed_scales=list(SPEED_SCALES),
                    frozen_layout_sha256=sha256(json.dumps(layout, separators=(',', ':')).encode()).hexdigest(),
                    qualification_denominator='scheduled, including missing launches after a cadence failure')
    report = json.loads(output.read_text(encoding='utf-8')) if output.exists() else dict(settings=settings, episodes=[])
    episodes = report['episodes']
    if report['settings'] != settings or len(episodes) > len(layout):
        raise ValueError('Checkpoint settings disagree with the frozen heading experiment')
    for planned, observed in zip(layout[:len(episodes)], episodes, strict=True):
        if any(observed[key] != value for key, value in planned.items()):
            raise ValueError('A checkpoint changed the frozen launcher tape or execution order')
    start = len(episodes) - int(bool(episodes and len(episodes[-1]['trials']) < len(MODES)))
    stop = len(layout) if limit is None else min(start + limit, len(layout))
    for index in range(start, stop):
        if index == len(episodes):
            episodes.append(dict(layout[index], trials={}))
        episode = episodes[index]
        for mode in episode['order']:
            if mode in episode['trials']:
                continue
            trial = experiment(episode['seed'], episode['launcher'], mode)
            trials = episode['trials']
            if trials and trial['initial_state_sha256'] != next(iter(trials.values()))['initial_state_sha256']:
                raise ValueError('Paired policies changed their native starting pose')
            trials[mode] = trial
            completed = [ep for ep in episodes if len(ep['trials']) == len(MODES)]
            if completed:
                report['summary'] = summarize(completed)
            report['complete'] = len(completed) == len(layout)
            write_checkpoint(output, report)
            rows = trial['rows']
            print(episode['seed'], mode, len(rows), sum(row['held'] for row in rows),
                  sum(row['qualified'] for row in rows), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--episodes-this-run', type=int)
    parser.add_argument('--output', type=Path, default=ROOT / 'fixed_heading_generalization.json')
    args = parser.parse_args()
    if args.episodes_this_run is not None and args.episodes_this_run < 1:
        parser.error('--episodes-this-run must be positive')
    if args.plan_only:
        for index in range(len(SEEDS)):
            episode = plan(index)
            print(episode['seed'], episode['scale'], episode['order'],
                  [tuple(round(value, 3) for value in spec) for _, spec in episode['launcher']])
        return
    validate(args.output, args.episodes_this_run)


if __name__ == '__main__':
    main()
