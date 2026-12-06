"""Try observed intermediate-height intercepts for otherwise unused carts."""

import argparse
from dataclasses import asdict, replace
from functools import partial
from itertools import product
import json

import numpy as np

from experiments.dual_burst import run_episode
from experiments.dual_burst_launches import _on_grid
from experiments.dual_burst_validation import EPS, GRAVITY, PHYSICS_STEP_S
from experiments.integrated_observed_catch import APEX_THRESHOLDS, BANDS
from experiments.learned_velocity_match import ROOT
from experiments.two_cart_arc_preshape import ArcPreshapeArm
from experiments.two_cart_arrival_margin import ArrivalMarginDispatcher, MIN_IDLE_MARGIN_S, MIN_IDLE_OFFER
from experiments.two_cart_catch import TwoCartWorld
from experiments.two_cart_conflict_launches import make_episode as make_conflict
from experiments.two_cart_dispatch import job_options, path_clearance
from experiments.two_cart_launches import make_episode as make_broad
from experiments.two_cart_margin_validation import audit_trial, cluster_draws, treatment
from experiments.two_cart_spacing_validation import END_BUFFER_S, stagger_second_pair
from experiments.two_cart_validation import compare, coverage
from scene_setup.two_cart_scene import CART_CLEARANCE_M


EXTRA_HEIGHTS_M = (.82, .95)
COHORTS = ((11411, 'conflict'), (11451, 'broad'), (11412, 'conflict'),
           (11413, 'conflict'), (11452, 'broad'), (11414, 'conflict'))


def observed_crossings(estimate, now):
    position, velocity = estimate.at(now)
    apex = position[2] + max(0., velocity[2])**2 / (-2. * estimate.gravity[2])
    preferred = np.searchsorted(APEX_THRESHOLDS, apex)
    for height in EXTRA_HEIGHTS_M:
        hit = estimate.descending_crossing(height)
        if hit is None or not .16 <= hit - now <= 1.15:
            continue
        point, incoming = estimate.at(hit)
        if incoming[2] < -.45:
            band = np.interp(height, BANDS, np.arange(len(BANDS)))
            yield hit, point, .055 * abs(band - preferred)


class IntermediateHeightDispatcher(ArrivalMarginDispatcher):
    """Keep original decisions, then check conservative additional routes."""

    def __init__(self):
        super().__init__()
        self.fallback_decisions = []

    def select(self, data, now, candidates, arms, flights):
        original = super().select(data, now, candidates, arms, flights)
        used_arms = {job.offer.arm for job in original}
        used_slots = {job.offer.slot for job in original}
        idle = [arm for arm in arms if arm.task is None and arm.index not in used_arms]
        if not candidates or not idle:
            return original

        alternate_crossings = {}
        for slot, track in candidates.items():
            if slot in used_slots or len(track.frames) < 6:
                continue
            age = now - track.first_estimate.time
            log = flights[slot].row.get('decision_log', ())
            collecting = log and log[-1]['reason'] == 'collecting_burst' and age < self.collection_wait_s - EPS
            if age >= .04 - EPS and not collecting:
                alternate_crossings[slot] = tuple(observed_crossings(track.estimate, now))
        fixed_paths = [arm.cart.path for arm in arms]
        for job in original:
            fixed_paths[job.offer.arm] = job.path
        menus = []
        for arm in idle:
            menu = [None]
            for slot, crossings in alternate_crossings.items():
                if not crossings:
                    continue
                for job in job_options(data, now, slot, candidates[slot], arm, arc_candidates=crossings):
                    if job.offer.mode != 'arc' or job.value < MIN_IDLE_OFFER:
                        continue
                    reserve = self.reserve(data, now, arm, job, flights[slot])
                    if reserve >= MIN_IDLE_MARGIN_S:
                        menu.append((job, reserve))
            menus.append(menu)

        best = []
        score = (0, 0.)
        for subset in product(*menus):
            added = [entry for entry in subset if entry is not None]
            slots = {job.offer.slot for job, _ in added}
            if len(added) != len(slots):
                continue
            rank = len(added), sum(job.value + .35 * reserve for job, reserve in added)
            if rank <= score:
                continue
            paths = fixed_paths.copy()
            for job, _ in added:
                paths[job.offer.arm] = job.path
            clearance = path_clearance(paths, now)
            if clearance >= CART_CLEARANCE_M + .025:
                score, best = rank, [(job, reserve, clearance) for job, reserve in added]
        for job, reserve, clearance in best:
            offer = job.offer
            self.fallback_decisions.append(dict(
                time_s=now, ball_id=offer.slot, arm=offer.arm, height_m=float(offer.point[2]),
                predicted_intercept_s=offer.hit, arrival_margin_s=reserve, route_clearance_m=clearance,
            ))
        return [*original, *(job for job, _, _ in best)]


class IntermediateHeightWorld(TwoCartWorld):
    def __init__(self, count, balls):
        super().__init__(count, balls, policy='margin', arm_class=ArcPreshapeArm,
                         dispatcher=IntermediateHeightDispatcher())

    def finish_episode(self, now, flights):
        return dict(super().finish_episode(now, flights), fallback_decisions=self.dispatcher.fallback_decisions)


def audit_fallback(result):
    rows = {row['id']: row for row in result['shots']}
    for event in result.get('fallback_decisions', ()):
        row = rows[event['ball_id']]
        if (row['forecast_s'] is None or event['time_s'] < row['forecast_s'] - EPS
                or event['time_s'] >= event['predicted_intercept_s']
                or min(abs(event['height_m'] - height) for height in EXTRA_HEIGHTS_M) > 1.e-8
                or event['arrival_margin_s'] < MIN_IDLE_MARGIN_S
                or event['route_clearance_m'] < CART_CLEARANCE_M + .025):
            raise ValueError('A fallback dispatch violated its observation, height or safety gate')
        assignment = next((item for item in row['decision_log']
                           if item['state'] == 'assigned' and item.get('arm') == event['arm']
                           and abs(item['time_s'] - event['time_s']) <= EPS), None)
        if assignment is None:
            raise ValueError('The selected fallback has no matching physical assignment')


def transitions(episodes, original='original', variant='fallback'):
    pairs = [(a, b) for ep in episodes for a, b in zip(ep[original]['shots'], ep[variant]['shots'], strict=True)]
    if any(a['id'] != b['id'] for a, b in pairs):
        raise ValueError('A paired trajectory comparison has mismatched launch identities')
    metrics = {
        'assigned': lambda row: row['arm'] is not None,
        'contacted': lambda row: row['contact_s'] is not None,
        'held': lambda row: bool(row['held']),
        'abandoned': lambda row: row['reason'] == 'abandoned',
    }
    return {name: dict(gained=sum(not fn(a) and fn(b) for a, b in pairs),
                       lost=sum(fn(a) and not fn(b) for a, b in pairs)) for name, fn in metrics.items()}


def validate(output, cohorts, *, blocks=6):
    episodes = []
    original = partial(TwoCartWorld, policy='margin', arm_class=ArcPreshapeArm)
    checkpoint_dir = ROOT / f'{output}_checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)
    gravity = np.asarray(GRAVITY, dtype=float)
    for index, (seed, cohort) in enumerate(cohorts):
        launcher = make_conflict if cohort == 'conflict' else make_broad
        episode = stagger_second_pair(launcher(seed, gravity, PHYSICS_STEP_S, blocks=blocks),
                                      gravity, PHYSICS_STEP_S)
        end = _on_grid(episode.duration_s + END_BUFFER_S, PHYSICS_STEP_S)
        episode = replace(episode, duration_s=end)
        order = ('original', 'fallback') if index % 2 == 0 else ('fallback', 'original')
        paired = dict(seed=seed, cohort=cohort, duration_s=episode.duration_s, run_order=order,
                      launcher=[asdict(offer) for offer in episode.launches])
        for policy in order:
            path = checkpoint_dir / f'{seed}_{policy}.json'
            if path.exists():
                result = json.loads(path.read_text(encoding='utf-8'))
            else:
                world = original if policy == 'original' else IntermediateHeightWorld
                result = run_episode(episode, 2, make_world=world)
            audit_trial(episode, result, 'margin')
            audit_fallback(result)
            if any(row['arm'] is not None and abs(row['end_s'] - end) < EPS for row in result['shots']):
                raise ValueError('A catch did not finish before the common evaluation horizon')
            if (policy == 'fallback') != ('fallback_decisions' in result):
                raise ValueError('The checkpoint was recorded with the wrong dispatcher')
            if not path.exists():
                temporary = path.with_suffix('.tmp')
                temporary.write_text(json.dumps(result, allow_nan=False) + '\n', encoding='utf-8')
                temporary.replace(path)
            paired[policy] = result
            rows = result['shots']
            print(f"{seed} {policy}: {sum(row['arm'] is not None for row in rows)} assigned, "
                  f"{result['held']} held, {result['qualified']} qualified, "
                  f"{len(result.get('fallback_decisions', ()))} extra offers", flush=True)
        episodes.append(paired)
    durations = np.asarray([episode['duration_s'] for episode in episodes])
    total = float(durations.sum())
    report = dict(
        seeds=[ep['seed'] for ep in episodes], launch_schedule='split_wave', added_heights_m=EXTRA_HEIGHTS_M, duration_s=total,
        launch_geometry=coverage(episodes), episodes=episodes, paired_counts=transitions(episodes),
        paired_qualified=compare(episodes, 'original', 'fallback', durations, cluster_draws(episodes)),
        policies={policy: treatment([ep[policy] for ep in episodes], total) for policy in ('original', 'fallback')},
    )
    (ROOT / f'{output}.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='two_cart_intermediate_dispatch_validation')
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--blocks', type=int, default=6)
    args = parser.parse_args()
    cohorts = COHORTS
    if args.seeds:
        selected = set(args.seeds)
        if not selected <= {seed for seed, _ in COHORTS} or len(selected) != len(args.seeds):
            parser.error('seeds must be unique members of the frozen validation cohort')
        cohorts = tuple(item for item in COHORTS if item[0] in selected)
    validate(args.output, cohorts, blocks=args.blocks)
