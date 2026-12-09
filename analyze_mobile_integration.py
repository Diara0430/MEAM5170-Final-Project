"""Aggregate preregistered scheduled slots and exact paired McNemar tests."""
from collections import defaultdict
from math import comb
from math import hypot
from pathlib import Path
import csv
import json
import sys
from statistics import median

from run_mobile_integration import OUT, POLICIES, PROFILES


def p_exact(a, b):
    n = a + b
    return 1. if not n else min(1., 2 * sum(comb(n, k) for k in range(min(a, b)+1)) / 2**n)


def main(phase):
    data = {}
    for file in sorted((OUT / phase).glob('*.json')):
        seed, profile, policy = file.stem.split('_')
        result = json.loads(file.read_text(encoding='utf-8'))
        by_shot = {int(row['shot']): row for row in result['rows']}
        if len(by_shot) != len(result['rows']) or result['scheduled'] != 3:
            raise ValueError(f'Unexpected slot structure: {file}')
        for shot in range(1, 4):
            row = by_shot.get(shot)
            data[(int(seed), profile, policy, shot)] = row
    policies = sorted({k[2] for k in data}, key=lambda x: list(POLICIES).index(x))
    seeds = sorted({k[0] for k in data})
    profiles = ('strong',) if phase == 'locked' else PROFILES
    expected = len(seeds)*len(profiles)*len(policies)*3
    if len(data) != expected:
        raise ValueError(f'Incomplete rectangular trial grid: {len(data)} of {expected}')
    summary = []
    for profile in profiles:
        for policy in policies:
            rows = [data[(seed, profile, policy, shot)] for seed in seeds for shot in range(1, 4)]
            vals = [r for r in rows if r is not None]
            summary.append(dict(profile=profile, policy=policy, scheduled=len(rows), launched=len(vals),
                touched=sum(r['contact_s'] is not None for r in vals), held=sum(r['held'] for r in vals),
                qualified=sum(r['qualified'] for r in vals)))
    comparison = []
    baseline = 'locked' if phase == 'locked' else 'native'
    for profile in profiles:
        for candidate in policies:
            if candidate == baseline:
                continue
            for outcome in ('held', 'qualified'):
                pairs = [(data[(s,profile,baseline,i)], data[(s,profile,candidate,i)])
                         for s in seeds for i in range(1,4)]
                pairs = [(int(bool(a and a[outcome])), int(bool(b and b[outcome]))) for a,b in pairs]
                lost = sum(a and not b for a,b in pairs)
                gained = sum(b and not a for a,b in pairs)
                comparison.append(dict(profile=profile,baseline=baseline,candidate=candidate,outcome=outcome,
                    pairs=len(pairs),baseline_only=lost,candidate_only=gained,p_exact=p_exact(lost,gained)))
    def write(name, rows):
        with (OUT/phase/name).open('w', newline='', encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    flat=[]
    for (seed,profile,policy,shot),r in sorted(data.items()):
        req=[] if r is None else r.get('base_requests', [])
        first=req[0] if req else None
        crossing=None if r is None else r.get('actual_crossing_s')
        eligible_crossing = (crossing is not None and (r['contact_s'] is None or crossing < r['contact_s']))
        near = [x for x in req if eligible_crossing and 0. <= crossing-x['time_s'] <= .040]
        last = near[-1] if near else None
        costs=[] if r is None else [x['cpu_ms'] for x in r.get('solver_times', [])]
        flat.append(dict(seed=seed,profile=profile,policy=policy,shot=shot,launched=int(r is not None),
            touched=int(bool(r and r['contact_s'] is not None)), held=int(bool(r and r['held'])),
            qualified=int(bool(r and r['qualified'])), peak_speed_rad_s=None if r is None else r['peak_speed'],
            peak_accel_rad_s2=None if r is None else r['peak_accel'],
            cart_travel_m=None if r is None else r.get('base_travel_m'),
            first_request_s=None if first is None else first['time_s'],
            first_request_x_m=None if first is None else first['displacement'][0],
            first_request_y_m=None if first is None else first['displacement'][1],
            first_predicted_crossing_s=None if first is None else first['crossing_s'],
            actual_crossing_s=crossing,
            actual_crossing_offset_m=None if r is None else r.get('actual_crossing_offset_m'),
            free_flight_crossing_in_radius=None if not eligible_crossing or r.get('actual_crossing_offset_m') is None
                else int(r['actual_crossing_offset_m'] <= .15),
            near_crossing_estimate_available=int(last is not None),
            near_crossing_predicted_in_radius=None if last is None else int(hypot(*last['offset'][:2]) <= .15),
            mpc_solve_count=len(costs), mpc_cpu_median_ms=median(costs) if costs else None))
    write('trials.csv',flat)
    write('summary.csv',summary)
    write('paired.csv',comparison)
    if phase == 'development':
        totals = {policy: (sum(r['qualified'] for r in summary if r['policy']==policy),
                           sum(r['held'] for r in summary if r['policy']==policy)) for policy in policies}
        candidates = [p for p in policies if p != 'native']
        chosen = max(candidates, key=lambda p: (*totals[p], -len(POLICIES[p]), -list(POLICIES).index(p)))
        print('development totals (qualified, held):', totals)
        print('frozen confirmation candidate:', chosen)
        (OUT/'selected_candidate.txt').write_text(chosen+'\n',encoding='utf-8')
    for row in summary:
        print(row)


if __name__ == '__main__':
    main(sys.argv[1])
