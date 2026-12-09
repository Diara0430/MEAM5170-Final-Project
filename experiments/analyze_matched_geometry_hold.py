"""Analyze matched first-contact geometry-support hold experiments."""
import argparse,csv
from collections import defaultdict
from pathlib import Path
from statistics import median
from experiments.analyze_full_hold_drift import analyze,read,save

POLICIES=('original','original_repeat','geometry_shadow','geometry_active')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args();args.output_dir.mkdir(parents=True,exist_ok=False)
    captures=read(args.input_dir/'captures.csv');trials=read(args.input_dir/'trials.csv')
    group=defaultdict(dict);summary=[];windows=[];pairs=[]
    for row in trials:
        key=(row['seed'],row['scenario']);policy=row['policy']
        if policy not in POLICIES or policy in group[key]:raise ValueError(f'Unexpected duplicate policy: {key}/{policy}')
        folder=args.input_dir/f'seed{key[0]}_case{key[1]}'
        outcome,items=analyze(row,read(folder/f'{policy}_digits.csv'),read(folder/f'{policy}_tangential.csv'),read(folder/f'{policy}_joints.csv'))
        if outcome['first_state_max_abs_diff']>1e-9:raise ValueError('First contact states do not match')
        outcome.update(seed=key[0],case=key[1],delivered_steps=int(row['geometry_delivered_steps']),
                       selected_mask=int(row['geometry_selected_mask']),max_extra_torque_Nm=float(row['geometry_max_torque_delta_Nm']),
                       peak_accel=float(row['peak_accel']))
        if policy=='geometry_shadow' and outcome['delivered_steps']!=0:raise ValueError('Shadow sent commands')
        if outcome['max_extra_torque_Nm']>.200001:raise ValueError('Geometry command bound violated')
        for x in items:x.update(seed=key[0],case=key[1])
        group[key][policy]=(row,outcome,items);summary.append(outcome);windows.extend(items)
    eligible={(r['seed'],r['case']) for r in captures if r['eligible']=='1'}
    if set(group)!=eligible:raise ValueError('Replay/capture eligibility mismatch')
    for key,g in sorted(group.items()):
        if set(g)!=set(POLICIES):raise ValueError(f'Missing branch: {key}')
        base,active=g['original'],g['geometry_active'];original=base[1];changed=active[1]
        base_speed=base[2][0]['median_weighted_tangent_mm_s'];active_speed=active[2][0]['median_weighted_tangent_mm_s']
        pairs.append(dict(seed=key[0],case=key[1],original_held=original['held'],active_held=changed['held'],
          original_qualified=original['qualified'],active_qualified=changed['qualified'],
          original_drift_mm=original['max_drift_mm'],active_drift_mm=changed['max_drift_mm'],
          drift_change_mm=changed['max_drift_mm']-original['max_drift_mm'],
          original_accel=original['peak_accel'],active_accel=changed['peak_accel'],
          accel_change=changed['peak_accel']-original['peak_accel'],
          original_tangent_mm_s=base_speed,active_tangent_mm_s=active_speed,
          tangent_change_mm_s=None if base_speed is None or active_speed is None else active_speed-base_speed,
          delivered_steps=changed['delivered_steps'],selected_mask=changed['selected_mask'],
          repeat_held=g['original_repeat'][1]['held'],shadow_held=g['geometry_shadow'][1]['held']))
    save(args.output_dir/'summary.csv',summary);save(args.output_dir/'windows.csv',windows);save(args.output_dir/'pairs.csv',pairs)
    for policy in POLICIES:
        g=[x for x in summary if x['policy']==policy]
        print(policy,'n',len(g),'held',sum(x['held'] for x in g),'qualified',sum(x['qualified'] for x in g),
              'delivered_trials',sum(x['delivered_steps']>0 for x in g))
    if pairs:
        print('active median drift delta (mm)',median(x['drift_change_mm'] for x in pairs),
              'active median accel delta',median(x['accel_change'] for x in pairs))


if __name__=='__main__':main()
