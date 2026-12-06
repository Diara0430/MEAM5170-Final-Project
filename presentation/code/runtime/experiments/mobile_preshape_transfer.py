"""Test the successful fast frontal grip on moderate-speed mobile catches."""

import argparse
from itertools import zip_longest
import json
from pathlib import Path
from statistics import median

import numpy as np

from experiments.fast_retention_catch import GATE_M_S, PRESHAPE_RAD
from experiments.learned_velocity_match import ROOT
from experiments.single_arm_paired_validation import fresh_tape, run_policy, summarize
from experiments.speed_range_catch import FLAT, RISE, SPEED_GROUPS, varied_front


SEEDS = tuple(range(13421, 13433))
MODERATE_CONFIRMATION_SEEDS = tuple(range(13441, 13453))
TRANSFER_GATE_M_S = 1.45
SPEED_GATES = {'original': GATE_M_S, 'transfer': TRANSFER_GATE_M_S}


def contact_summary(rows):
    touched = [row for row in rows if row['contact_s'] is not None]
    by_outcome = {}
    for name, held in (('held', True), ('lost_after_touch', False)):
        contacts = [row for row in touched if bool(row['held']) == held]
        support = [row['contact_capture_trace']['first_opposition_after_touch_s'] for row in contacts]
        formed = [float(value) for value in support if value is not None]
        by_outcome[name] = dict(touched=len(contacts), applied_plan=sum(row['plans'] > 0 for row in contacts),
                                formed_opposition=sum(value is not None for value in support),
                                formed_by_120ms=sum(value <= .120 + 1.e-9 for value in formed),
                                median_first_opposition_ms=1000. * median(formed) if formed else None)
    return dict(launched=len(rows), touched=len(touched), held=sum(r['held'] for r in rows),
                qualified=sum(r['qualified'] for r in rows),
                strong_preshape=sum(r.get('retention_preshape_angle_rad') == PRESHAPE_RAD for r in rows),
                by_outcome=by_outcome)


def transfer_outcomes(episodes):
    result = {}
    scheduled = sum(kind == 'short' and TRANSFER_GATE_M_S <= spec[2] < GATE_M_S
                    for episode in episodes for kind, spec in episode['launcher'])
    for name in SPEED_GATES:
        all_rows = [row for episode in episodes for row in episode[name]['rows']]
        moderate = [row for episode in episodes for (kind, spec), row in zip(episode['launcher'], episode[name]['rows'])
                    if kind == 'short' and TRANSFER_GATE_M_S <= spec[2] < GATE_M_S]
        result[name] = dict(all=contact_summary(all_rows), moderate=dict(scheduled=scheduled, **contact_summary(moderate)))
    return result


def held_pairs(episodes):
    gains = losses = 0
    deltas = []
    durations = []
    for episode in episodes:
        pairs = zip_longest(episode['original']['rows'], episode['transfer']['rows'])
        outcomes = [(bool(a and a['held']), bool(b and b['held'])) for a, b in pairs]
        gained = sum(b and not a for a, b in outcomes)
        lost = sum(a and not b for a, b in outcomes)
        gains += gained
        losses += lost
        deltas.append(gained - lost)
        durations.append(2.5 * len(episode['launcher']))
    draw = np.random.default_rng(711).integers(len(episodes), size=(10000, len(episodes)))
    rates = 60. * np.asarray(deltas)[draw].sum(axis=1) / np.asarray(durations)[draw].sum(axis=1)
    return dict(gains=gains, losses=losses, episode_bootstrap_95_per_minute=np.quantile(rates, [.025, .975]).tolist())


def confirmation_tape(seed):
    tape, groups = fresh_tape('mobile', seed)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 941]))
    front_ids = [i for i, label in enumerate(groups) if label in ('horizontal', 'rising')]
    for column, index in enumerate(front_ids):
        rising = groups[index] == 'rising'
        speed = rng.uniform(*SPEED_GROUPS[1 + (seed + column) % 2])
        tape[index] = varied_front(RISE if rising else FLAT, speed, rising, rng)
    return tape, groups


def validate(path, count=None, *, confirm_moderate=False):
    seeds = MODERATE_CONFIRMATION_SEEDS if confirm_moderate else SEEDS
    settings = dict(seeds=list(seeds), speed_gates=SPEED_GATES, shared_release='mobile_release')
    if confirm_moderate:
        settings['front_speeds_m_s'] = [list(band) for band in SPEED_GROUPS[1:3]]
    saved = json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(settings=settings, episodes=[])
    episodes = saved['episodes']
    if saved['settings'] != settings or tuple(item['seed'] for item in episodes) != seeds[:len(episodes)]:
        raise ValueError('The existing report does not match this frozen experiment')
    end = len(seeds) if count is None else min(len(seeds), len(episodes) + count)
    for index in range(len(episodes), end):
        seed = seeds[index]
        tape, groups = confirmation_tape(seed) if confirm_moderate else fresh_tape('mobile', seed)
        order = tuple(SPEED_GATES)
        if index % 2:
            order = order[::-1]
        item = dict(seed=seed, launcher=tape, groups=groups, order=order)
        for name in order:
            item[name] = run_policy('mobile', seed, tape, 'mobile_release', record_release=True,
                                    mobile_preshape_gate=SPEED_GATES[name])
            rows = item[name]['rows']
            print(seed, name, len(rows), sum(row['held'] for row in rows), sum(row['qualified'] for row in rows), flush=True)
        episodes.append(item)
        report = dict(settings=settings, episodes=episodes, complete=len(episodes) == len(seeds),
                      contact=transfer_outcomes(episodes), held_pairs=held_pairs(episodes),
                      **summarize(episodes, 'transfer', 'mobile', baseline='original'))
        stage = path.with_suffix('.tmp')
        stage.write_text(json.dumps(report, allow_nan=False) + '\n', encoding='utf-8')
        stage.replace(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--episodes-this-run', type=int)
    parser.add_argument('--confirm-moderate', action='store_true')
    args = parser.parse_args()
    if args.episodes_this_run is not None and args.episodes_this_run < 1:
        parser.error('--episodes-this-run must be positive')
    default = 'mobile_preshape_transfer_confirmation.json' if args.confirm_moderate else 'mobile_preshape_transfer.json'
    validate(args.output or ROOT / default, args.episodes_this_run, confirm_moderate=args.confirm_moderate)
