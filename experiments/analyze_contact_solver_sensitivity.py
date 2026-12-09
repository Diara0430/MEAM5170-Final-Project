"""Analyze matched-state MuJoCo contact solver sensitivity recordings."""
import argparse,hashlib,json
from collections import defaultdict
from pathlib import Path
from statistics import median
import numpy as np
from experiments.analyze_full_hold_drift import analyze,read,save



def compare_state(left,right):
    with np.load(left,allow_pickle=False) as a,np.load(right,allow_pickle=False) as b:
        if set(a.files)!=set(b.files):raise ValueError('Different snapshot fields')
        diffs=[]
        for key in a.files:
            if a[key].shape!=b[key].shape:raise ValueError(f'Different shape: {key}')
            if not np.all(np.isfinite(a[key])) or not np.all(np.isfinite(b[key])):raise ValueError(f'Non-finite snapshot: {key}')
            if a[key].size:diffs.append(float(np.max(np.abs(a[key]-b[key]))))
    return max(diffs,default=0.)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args();args.output_dir.mkdir(parents=True,exist_ok=False)
    metadata=json.loads((args.input_dir/'metadata.json').read_text(encoding='utf-8'))
    configs={name:int(n) for name,n in metadata['variants']}
    if len(configs)!=len(metadata['variants']) or configs.get('baseline')!=0 or configs.get('baseline_repeat')!=0:
        raise ValueError('Invalid solver variants metadata')
    alternatives=tuple(name for name in configs if name not in ('baseline','baseline_repeat'))
    if not alternatives or any(configs[n]<1 for n in alternatives):raise ValueError('No positive NoSlip alternatives')
    captures=read(args.input_dir/'captures.csv');group=defaultdict(dict);summary=[];windows=[];pairs=[]
    for trial in read(args.input_dir/'trials.csv'):
        key=(trial['seed'],trial['scenario']);policy=trial['policy']
        if policy not in configs or policy in group[key] or int(trial['noslip_iterations'])!=configs[policy]:
            raise ValueError(f'Invalid policy or iteration count: {key}/{policy}')
        folder=args.input_dir/f'seed{key[0]}_case{key[1]}'
        state_diff=compare_state(folder/'baseline_state.npz',folder/f'{policy}_state.npz')
        if state_diff>1e-9 or abs(state_diff-float(trial['intervention_state_max_abs_diff']))>1e-9:
            raise ValueError(f'Unmatched intervention state: {key}/{policy}')
        outcome,items=analyze(trial,read(folder/f'{policy}_digits.csv'),read(folder/f'{policy}_tangential.csv'),read(folder/f'{policy}_joints.csv'))
        outcome.update(seed=key[0],case=key[1],noslip_iterations=int(trial['noslip_iterations']),
                       intervention_state_diff=state_diff,peak_accel=float(trial['peak_accel']))
        for item in items:item.update(seed=key[0],case=key[1])
        summary.append(outcome);windows.extend(items);group[key][policy]=(outcome,items)
    eligible={(r['seed'],r['case']) for r in captures if r['eligible']=='1'}
    if eligible!=set(group):raise ValueError('Capture and replay mismatch')
    for key,g in sorted(group.items()):
        if set(g)!=set(configs):raise ValueError(f'Missing branch: {key}')
        folder=args.input_dir/f'seed{key[0]}_case{key[1]}'
        for suffix in ('digits','tangential','joints'):
            left=(folder/f'baseline_{suffix}.csv').read_bytes();right=(folder/f'baseline_repeat_{suffix}.csv').read_bytes()
            if hashlib.sha256(left).digest()!=hashlib.sha256(right).digest():raise ValueError(f'Baseline repeat differs: {key}/{suffix}')
        base=g['baseline']
        for policy in alternatives:
            alternative=g[policy];bv=base[1][0]['median_weighted_tangent_mm_s'];av=alternative[1][0]['median_weighted_tangent_mm_s']
            pairs.append(dict(seed=key[0],case=key[1],policy=policy,
                baseline_held=base[0]['held'],alternative_held=alternative[0]['held'],
                baseline_qualified=base[0]['qualified'],alternative_qualified=alternative[0]['qualified'],
                baseline_drift_mm=base[0]['max_drift_mm'],alternative_drift_mm=alternative[0]['max_drift_mm'],
                drift_delta_mm=alternative[0]['max_drift_mm']-base[0]['max_drift_mm'],
                baseline_tangent_mm_s=bv,alternative_tangent_mm_s=av,
                tangent_delta_mm_s=None if bv is None or av is None else av-bv,
                baseline_accel=base[0]['peak_accel'],alternative_accel=alternative[0]['peak_accel'],
                acceleration_delta=alternative[0]['peak_accel']-base[0]['peak_accel']))
    save(args.output_dir/'summary.csv',summary);save(args.output_dir/'windows.csv',windows);save(args.output_dir/'pairs.csv',pairs)
    for policy in alternatives:
        values=[x['drift_delta_mm'] for x in pairs if x['policy']==policy]
        if values:print(policy,'pairs',len(values),'median_drift_delta_mm',round(median(values),4),
                        'lower',sum(v< -1e-6 for v in values),'higher',sum(v>1e-6 for v in values))
    print(f'Validated {len(group)} intervention states, {len(summary)} strict scores and baseline repeats.')

if __name__=='__main__':main()
