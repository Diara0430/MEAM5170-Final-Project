"""Analyze exploratory closed-loop timestep results without claiming convergence."""
import argparse,hashlib,math
from collections import defaultdict
from pathlib import Path
from experiments.analyze_full_hold_drift import analyze,read,save


def validate_launches(group):
    if set(group)!={1.,2.} or any(len(group[dt])!=13 for dt in (1.,2.)):
        raise ValueError('Missing timestep launch fixture')
    if not all(math.isfinite(x) for dt in (1.,2.) for x in group[dt]):
        raise ValueError('Non-finite launch fixture')
    if max(abs(a-b) for a,b in zip(group[1.],group[2.]))>1e-12:
        raise ValueError('Launch fixture differs across timesteps')



def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input-dir',required=True,type=Path);p.add_argument('--output-dir',required=True,type=Path)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
    captures=read(a.input_dir/'captures.csv');fixtures=read(a.input_dir/'fixtures.csv');trials=read(a.input_dir/'trials.csv')
    launches=defaultdict(dict)
    for x in fixtures:
        key=(x['seed'],x['case']);dt=float(x['dt_ms'])
        if dt in launches[key]:raise ValueError('Duplicate timestep fixture')
        launches[key][dt]=[float(x[f'launch_{i}']) for i in range(13)]
    for key,g in launches.items():
        validate_launches(g)
    group=defaultdict(dict);summary=[];windows=[];pairs=[]
    for row in trials:
        key=(row['seed'],row['scenario'],float(row['dt_ms']));policy=row['policy']
        if policy not in ('original','original_repeat') or policy in group[key]:raise ValueError(f'Unexpected branch {key}/{policy}')
        folder=a.input_dir/f'seed{key[0]}_case{key[1]}_dt{round(key[2])}'
        result,items=analyze(row,read(folder/f'{policy}_digits.csv'),read(folder/f'{policy}_tangential.csv'),read(folder/f'{policy}_joints.csv'),dt_ms=key[2])
        if result['first_state_max_abs_diff']>1e-9:raise ValueError('Within-dt contact-state mismatch')
        result.update(seed=key[0],case=key[1],dt_ms=key[2],peak_accel=float(row['peak_accel']))
        for x in items:x.update(seed=key[0],case=key[1],dt_ms=key[2])
        summary.append(result);windows.extend(items);group[key][policy]=(result,items)
    eligible={(r['seed'],r['case'],float(r['dt_ms'])) for r in captures if r['eligible']=='1'}
    if eligible!=set(group):raise ValueError('Capture/replay mismatch')
    for key,g in group.items():
        if set(g)!={'original','original_repeat'}:raise ValueError(f'Missing branch {key}')
        folder=a.input_dir/f'seed{key[0]}_case{key[1]}_dt{round(key[2])}'
        for suffix in ('digits','tangential','joints'):
            if hashlib.sha256((folder/f'original_{suffix}.csv').read_bytes()).digest()!=hashlib.sha256((folder/f'original_repeat_{suffix}.csv').read_bytes()).digest():raise ValueError(f'Baseline repeat differs {key}/{suffix}')
    for seed,case in sorted(launches):
        if (seed,case,1.) not in group or (seed,case,2.) not in group:continue
        one=group[(seed,case,1.)]['original'][0];two=group[(seed,case,2.)]['original'][0]
        pairs.append(dict(seed=seed,case=case,held_2ms=two['held'],held_1ms=one['held'],qualified_2ms=two['qualified'],qualified_1ms=one['qualified'],
            contact_s_2ms=two['first_contact_s'],contact_s_1ms=one['first_contact_s'],drift_mm_2ms=two['max_drift_mm'],drift_mm_1ms=one['max_drift_mm'],
            acceleration_2ms=two['peak_accel'],acceleration_1ms=one['peak_accel']))
    for name,rows in (('summary.csv',summary),('windows.csv',windows),('pairs.csv',pairs)):save(a.output_dir/name,rows)
    print('Validated',len(launches),'identical launch fixtures,',len(group),'within-dt matched capture groups,',len(summary),'scored branches.')
    for dt in (2.,1.):
        g=[x for x in summary if x['policy']=='original' and x['dt_ms']==dt]
        print(f'{dt:g}ms: held={sum(x["held"] for x in g)}/{len(g)} qualified={sum(x["qualified"] for x in g)}/{len(g)}')

if __name__=='__main__':main()
