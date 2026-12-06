"""Recompute paired fixed-arm and cart-arm evidence from physical archives."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

import numpy as np


SOURCES = (
    ('fixed', 'single_arm_fixed_preshape_highspeed_confirmation', 'base', 'fixed_fast_preshape'),
    ('fixed', 'single_arm_fixed_fast_preshape_frozen', 'base', 'fixed_fast_preshape'),
    ('fixed', 'single_arm_fixed_observed_tactile_confirmation', 'shadow', 'tactile'),
    ('fixed', 'fixed_preshape_tactile_confirmation', 'shadow', 'tactile'),
    ('fixed', 'fixed_retention_close_dev', 'stock', 'unloaded105'),
    ('fixed', 'single_arm_fixed_continuity_arc_frozen', 'base', 'continuity'),
    ('fixed', 'single_arm_fixed_continuity_front_frozen', 'base', 'continuity'),
    ('fixed', 'single_arm_fixed_tilt_validation', 'base', 'tilt'),
    ('mobile', 'fast_retention_validation', False, True),
    ('mobile', 'fast_retention_replication', False, True),
    ('mobile', 'wrist_release_reset_validation', 'preshape', 'arm_reset'),
    ('mobile', 'wrist_release_reset_validation', 'preshape', 'wrist_reset'),
    ('mobile', 'single_arm_mobile_release_timing_validation', 'base', 'mobile_release'),
    ('mobile', 'single_arm_mobile_release_timing_validation', 'mobile_release', 'mobile_release_40ms'),
    ('mobile', 'single_arm_mobile_release_confirmation', 'mobile_release_shadow', 'mobile_release'),
    ('mobile', 'single_arm_mobile_release_pace_stress', 'mobile_release_shadow', 'mobile_release'),
    ('mobile', 'mobile_preshape_transfer', 'original', 'transfer'),
    ('mobile', 'mobile_preshape_transfer_confirmation', 'original', 'transfer'),
    ('mobile', 'mobile_plan_gated_confirmation', 'original', 'plan_gated'),
    ('mobile', 'mobile_plan_gated_suffix_confirmation', 'original', 'plan_gated'),
    ('mobile', 'mobile_post_tip_wrist_development', 'shadow_return', 'active_return'),
    ('mobile', 'mobile_post_tip_wrist_confirmation', 'shadow_return', 'active_return'),
)


def read(path, name):
    return json.loads((path / f'{name}.json').read_text(encoding='utf-8'))


def scores(pairs):
    out = {}
    for name in ('held', 'qualified'):
        a = np.asarray([bool(old and old[name]) for old, _ in pairs], dtype=bool)
        b = np.asarray([bool(new and new[name]) for _, new in pairs], dtype=bool)
        out[name] = dict(stock=int(a.sum()), candidate=int(b.sum()), gains=int((~a & b).sum()),
                         losses=int((a & ~b).sum()))
    return out


def cluster_interval(blocks, numerator, denominator):
    effects = np.asarray([numerator(block) for block in blocks])
    units = np.asarray([denominator(block) for block in blocks])
    positive = units > 0
    effects, units = effects[positive], units[positive]
    if len(units) < 2:
        return None
    picks = np.random.default_rng(7127).integers(len(units), size=(10000, len(units)))
    return np.quantile(effects[picks].sum(axis=1) / units[picks].sum(axis=1), [.025, .975]).tolist()


def outcome(row):
    if row is None:
        return 'not_launched'
    if row['qualified']:
        return 'qualified'
    if row['held']:
        limits = []
        for key, bound in (('peak_accel', 4.), ('peak_speed', 1.), ('force_fraction', 1.000001)):
            if row.get(key) is not None and row[key] > bound:
                limits.append(key)
        if row.get('margin') is not None and row['margin'] < 0.:
            limits.append('joint_margin')
        return 'held_over_limit:' + '+'.join(limits or ['unspecified'])
    if row.get('contact_s') is not None:
        return 'touch_lost_with_plan' if row.get('plan_s') is not None else 'touch_lost_without_plan'
    return 'no_touch_with_plan' if row.get('plan_s') is not None else 'no_touch_without_plan'


def features(row):
    cue = row.get('preshape_trace') or row.get('contact_capture_trace') or {}
    plan = cue.get('first_plan') or {}
    result = dict(observed_speed_at_cue_m_s=plan.get('observed_front_speed_m_s',
                                                    row.get('fast_preshape_observed_speed_m_s')),
                  planned_lead_at_cue_ms=None if plan.get('lead_s') is None else 1000. * plan['lead_s'],
                  physically_measured_precontact_speed_m_s=row.get('precontact_horizontal_speed_m_s'),
                  touch_accel_20ms_rad_s2=row.get('peak_contact20_rad_s2'))
    if cue and row.get('contact_s') is not None:
        result['opposition_seen'] = cue.get('first_opposition_after_touch_s') is not None
    if row.get('contact_s') is not None and row.get('plan_s') is not None:
        result['actual_first_plan_to_touch_ms'] = 1000. * (row['contact_s'] - row['plan_s'])
    if all(row.get(k) is not None for k in ('actual_contact_ball', 'actual_contact_palm', 'precontact_ball_velocity')):
        v = np.asarray(row['precontact_ball_velocity'])
        delta = np.asarray(row['actual_contact_ball']) - row['actual_contact_palm']
        if np.linalg.norm(v) > 0.:
            unit = v / np.linalg.norm(v)
            signed = float(delta @ unit)
            result.update(signed_along_line_offset_mm=1000. * signed,
                          transverse_offset_mm=1000. * float(np.linalg.norm(delta - signed * unit)))
    return {name: value for name, value in result.items() if value is not None}


def flips(pairs):
    result = {}
    for name, winning, losing in (('gain', 1, 0), ('loss', 0, 1)):
        selected = [pair for pair in pairs if pair[winning] and pair[winning]['qualified']
                    and not (pair[losing] and pair[losing]['qualified'])]
        both_touch = [pair for pair in selected if all(row and row.get('contact_s') is not None for row in pair)]
        features_by_policy = [defaultdict(list), defaultdict(list)]
        for pair in both_touch:
            for row, telemetry in zip(pair, features_by_policy, strict=True):
                for key, value in features(row).items():
                    telemetry[key].append(value)
        feature_summary = [{key: dict(n=len(values), **(
                                {'positive': sum(values)} if key == 'opposition_seen' else {'median': median(values)}))
                            for key, values in telemetry.items()}
                           for telemetry in features_by_policy]
        result[name] = dict(count=len(selected), opposing_policy_outcome=dict(Counter(outcome(pair[losing])
                               for pair in selected)), both_physically_touched=len(both_touch),
                            stock_touch_features=feature_summary[0], candidate_touch_features=feature_summary[1])
    return result


def rows_pair(left, right, count):
    for rows in (left, right):
        if [row['shot'] for row in rows] != list(range(1, len(rows) + 1)) or len(rows) > count:
            raise ValueError('Physical rows are not a chronological prefix of scheduled shots')
    return list(zip(left + [None] * (count - len(left)), right + [None] * (count - len(right)), strict=True))


def continuous_blocks(report, platform, before, after):
    settings = report.get('settings', {})
    default_period = settings.get('period_s', settings.get('cadence_s', 3. if platform == 'fixed' else 2.5))
    if 'episodes' in report:
        for episode in report['episodes']:
            left, right = (episode[policy] for policy in (before, after))
            count = len(episode['launcher'])
            pairs = rows_pair(left['rows'], right['rows'], count)
            exact = any(left.get(key) and left[key] == right.get(key)
                        for key in ('boundary_sha256', 'initial_state_sha256'))
            yield dict(seed=episode['seed'], groups=episode['groups'], pairs=pairs, exact_start=exact,
                       period=episode.get('period_s', default_period), prefix=bool(episode.get('common_prefix')),
                       stops=(left['cadence_failure'] is not None, right['cadence_failure'] is not None))
        return
    grouped = defaultdict(dict)
    for sequence in report['sequences']:
        key = sequence.get('policy', sequence.get('variant'))
        if key in (before, after):
            grouped[sequence['seed']][key] = sequence
    for seed, pair in grouped.items():
        left, right = (pair[policy] for policy in (before, after))
        if left['launcher'] != right['launcher']:
            raise ValueError('The legacy pair changed physical launch commands')
        planned = left['launcher']
        yield dict(seed=seed, groups=[shot[0] for shot in planned],
                   pairs=rows_pair(left['results'], right['results'], len(planned)), exact_start=False,
                   period=report['period_s'], prefix=False,
                   stops=(left['cadence_violation'] is not None, right['cadence_violation'] is not None))


def summarize_blocks(blocks):
    pairs = [pair for block in blocks for pair in block['pairs']]
    result = scores(pairs)
    delta = lambda block: sum(int(bool(new and new['qualified'])) - int(bool(old and old['qualified']))
                              for old, new in block['pairs'])
    seconds = sum(block['period'] * len(block['pairs']) for block in blocks)
    launched = [sum(pair[i] is not None for pair in pairs) for i in range(2)]
    deadlines = [{key: sum((pair[i].get(key) or 0) for pair in pairs if pair[i] is not None)
                  for key in ('qp_overruns', 'arm_deadline_misses')} for i in range(2)]
    raw_q = result['qualified']
    result.update(scheduled=len(pairs), scheduled_seconds=seconds, launched=launched,
                  both_launched=sum(all(pair) for pair in pairs), deadline_events=deadlines,
                  qualification_percent=[100. * raw_q[key] / len(pairs) for key in ('stock', 'candidate')],
                  paired_95_percent_points=cluster_interval(blocks, lambda block: 100. * delta(block),
                                                            lambda block: len(block['pairs'])),
                  qualified_per_scheduled_minute=[60. * raw_q[key] / seconds for key in ('stock', 'candidate')],
                  paired_95_per_scheduled_minute=cluster_interval(blocks, lambda block: 60. * delta(block),
                                                                 lambda block: block['period'] * len(block['pairs'])),
                  cadence_stops=[sum(block['stops'][i] for block in blocks) for i in range(2)], flip_evidence=flips(pairs))
    return result


def continuous(report, platform, name, before, after):
    blocks = list(continuous_blocks(report, platform, before, after))
    if len({block['seed'] for block in blocks}) != len(blocks):
        raise ValueError('A launcher seed contributed more than one nominal independent cluster')
    groups = defaultdict(list)
    for block in blocks:
        for group, pair in zip(block['groups'], block['pairs'], strict=True):
            groups[group].append(pair)
    rates = summarize_blocks(blocks)
    expected = report.get('policies', {})
    if before in expected and after in expected:
        supplied = [expected[policy]['qualified'] for policy in (before, after)]
        if supplied != [rates['qualified'][key] for key in ('stock', 'candidate')]:
            raise ValueError('Archived overall score and the physical rows disagree')
    periods = sorted({block['period'] for block in blocks})
    by_period = {str(period): summarize_blocks([b for b in blocks if b['period'] == period]) for period in periods}
    if len(periods) == 1:
        by_period = None
    return dict(source=f'{name}.json', platform=platform, stock_policy=before, candidate_policy=after,
                unique_tape_seeds=len(blocks), periods_s=periods, proven_common_start_tapes=sum(b['exact_start'] for b in blocks),
                shared_prefix_tapes=sum(b['prefix'] for b in blocks), scores=rates, by_cadence_s=by_period,
                by_launcher_group={group: dict(scheduled=len(pairs), **scores(pairs)) for group, pairs in groups.items()})


def isolated_mobile(path):
    name = 'mobile_plan_gated_preshape'
    report = read(path, name)
    all_clusters, eligible_clusters = [], []
    for starting in report['starts']:
        shots, eligible = [], []
        for case in starting['cases']:
            if starting['missing_reason'] is not None:
                if 'original' in case or 'plan_gated' in case:
                    raise ValueError('A cadence-blocked clone unexpectedly contains policy results')
                continue
            left, right = (case[key] for key in ('original', 'plan_gated'))
            shots.append((left, right))
            cue_a, cue_b = (row['preshape_trace']['first_plan'] for row in (left, right))
            if (case['first_plan_match'] == 'exact_first_plan' and cue_a == cue_b and cue_a is not None
                    and cue_a['eligibility'] == 'eligible'):
                eligible.append((left, right))
        all_clusters.append(shots)
        eligible_clusters.append(eligible)

    def paired(clusters):
        pairs = [pair for group in clusters for pair in group]
        qdiff = lambda cluster: sum(int(b['qualified']) - int(a['qualified']) for a, b in cluster)
        return dict(pairs=len(pairs), clusters_with_pairs=sum(bool(group) for group in clusters), **scores(pairs),
                    opposition=[sum(row[i]['preshape_trace']['first_opposition_after_touch_s'] is not None for row in pairs)
                                for i in range(2)],
                    qualified_change_cluster_95_percent_points=cluster_interval(clusters, lambda x: 100. * qdiff(x), len),
                    flip_evidence=flips(pairs))
    return dict(source=f'{name}.json', scheduled=report['summary']['scheduled'],
                missing=report['summary']['missing'], design='Independent launches cloned from a common native prefix state.',
                all_realized=paired(all_clusters), exact_eligible=paired(eligible_clusters))


def audit(path):
    comparisons = [continuous(read(path, src), platform, src, before, after)
                   for platform, src, before, after in SOURCES]
    standalone = read(path, 'fixed_contact_outcome_pose_original_384')['summary']
    fixed_combo = read(path, 'fixed_preshape_tactile_confirmation')
    mobile_suffix = read(path, 'mobile_plan_gated_suffix_confirmation')
    return dict(metric_notes=dict(
                    main='Seven-axis compliant stable hold per scheduled throw. Missing throws after cadence failure are failures.',
                    throughput='Qualification per scheduled minute is a secondary continuous-cadence rate. No rate for isolated clones.',
                    intervals='Bootstrap 10000 paired draws over entire launcher seeds or independent shared starting states. Intervals are marginal, descriptive and unadjusted for multiple comparisons.',
                    attribution='Touch geometry is measured after the proposed policy could already affect the ball. Only identical pre-cue states and verified intervention distinguish direct effects from carryover and deadline variation.',
                    local_optimum='Freeze platform, launcher distribution, cadence, stock constraints, practical qualification-rate margin and the small parameter neighborhood. Call practical local optimality only when simultaneous upper paired bounds for all feasible neighbors are below the margin, with cadence and compliance checks. An upper bound below zero is stronger evidence for that specific discrete comparison. Choose settings in development and confirm one frozen candidate on genuinely untouched tapes.',
                    deadline_parity='Serial runs and crossed mode order with shared sensor noise. Check actual application timing, native/camera hashes, QP and arm deadline misses, staged drops and release-cadence changes.',
                    not_pooled='Each comparison keeps its own baseline. Shared development sources, blocks or different stages are not merged.'),
                standalone_fixed_submission_benchmark=standalone, continuous_comparisons=comparisons,
                exact_isolated_mobile=isolated_mobile(path),
                mechanism_reports=dict(fixed_tactile_on_stronger_hand=fixed_combo['admissions'],
                                       fixed_first_tactile_activations=fixed_combo['attribution']['first_actual_activations'],
                                       mobile_suffix_first_exact=mobile_suffix['mechanics_attribution']['first_increment_exact_cue'],
                                       mobile_suffix_downstream_arc=mobile_suffix['mechanics_attribution']['arc_after_increment']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=Path('runs'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or args.runs / 'single_arm_evidence_audit.json'
    report = audit(args.runs)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    for item in report['continuous_comparisons']:
        q = item['scores']['qualified']
        print(item['source'], item['stock_policy'], item['candidate_policy'], q, item['scores']['scheduled'])


if __name__ == '__main__':
    main()
