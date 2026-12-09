"""Analyze matched-state friction and contact-time-constant sensitivity."""
import argparse,hashlib,json,math
from collections import defaultdict
from pathlib import Path
from statistics import median
from experiments.analyze_contact_solver_sensitivity import compare_state
from experiments.analyze_full_hold_drift import analyze,read,save


def validate_effective(actual,baseline,scale,timeconst):
    if len(actual)!=4 or len(baseline)!=4 or not math.isfinite(scale) or scale<=0:
        raise ValueError('Invalid contact parameters')
    if timeconst is not None and (not math.isfinite(timeconst) or timeconst<=0):
        raise ValueError('Invalid time constant')
    if not all(math.isfinite(x) for x in actual+baseline):raise ValueError('Non-finite contact parameter')
    expected=[baseline[0]*scale,baseline[1]*scale,
              baseline[2] if timeconst is None else timeconst,
              baseline[3] if timeconst is None else timeconst]
    if any(abs(x-y)>1e-8 for x,y in zip(actual,expected)):
        raise ValueError(f'Unexpected effective contact values: {actual} != {expected}')



def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input-dir',required=True,type=Path);p.add_argument('--output-dir',required=True,type=Path)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
    meta=json.loads((a.input_dir/'metadata.json').read_text(encoding='utf-8'))
    configs={name:(float(scale),None if tc is None else float(tc)) for name,scale,tc in meta['variants']}
    if len(configs)!=len(meta['variants']) or configs.get('baseline')!=(1.,None) or configs.get('baseline_repeat')!=(1.,None):raise ValueError('Invalid parameter metadata')
    alternatives=[x for x in configs if x not in ('baseline','baseline_repeat')]
    group=defaultdict(dict);summary=[];windows=[];pairs=[];effective=[]
    captures=read(a.input_dir/'captures.csv')
    for trial in read(a.input_dir/'trials.csv'):
        key=(trial['seed'],trial['scenario']);policy=trial['policy']
        if policy not in configs or policy in group[key]:raise ValueError(f'Invalid policy {key}/{policy}')
        scale,tc=configs[policy]
        parsed_tc=None if trial['timeconst_s']=='' else float(trial['timeconst_s'])
        if abs(float(trial['friction_scale'])-scale)>1e-12 or parsed_tc!=tc:raise ValueError('Stored material settings differ from metadata')
        folder=a.input_dir/f'seed{key[0]}_case{key[1]}'
        state_diff=compare_state(folder/'baseline_state.npz',folder/f'{policy}_state.npz')
        if state_diff>1e-9 or abs(state_diff-float(trial['intervention_state_max_abs_diff']))>1e-9:raise ValueError('Snapshot mismatch')
        outcome,items=analyze(trial,read(folder/f'{policy}_digits.csv'),read(folder/f'{policy}_tangential.csv'),read(folder/f'{policy}_joints.csv'))
        outcome.update(seed=key[0],case=key[1],friction_scale=scale,timeconst_s=tc,intervention_state_diff=state_diff,peak_accel=float(trial['peak_accel']))
        for x in items:x.update(seed=key[0],case=key[1])
        summary.append(outcome);windows.extend(items);group[key][policy]=(trial,outcome,items)
    eligible={(r['seed'],r['case']) for r in captures if r['eligible']=='1'}
    if set(group)!=eligible:raise ValueError('Eligible capture mismatch')
    for key,g in sorted(group.items()):
        if set(g)!=set(configs):raise ValueError(f'Missing branch: {key}')
        folder=a.input_dir/f'seed{key[0]}_case{key[1]}'
        for suffix in ('digits','tangential','joints'):
            if hashlib.sha256((folder/f'baseline_{suffix}.csv').read_bytes()).digest()!=hashlib.sha256((folder/f'baseline_repeat_{suffix}.csv').read_bytes()).digest():
                raise ValueError(f'Baseline repeat differs: {key}/{suffix}')
        base=g['baseline'];bm=float(base[0]['effective_mu_min']);bx=float(base[0]['effective_mu_max']);bt=float(base[0]['effective_solref_min']);bu=float(base[0]['effective_solref_max'])
        for name,(trial,outcome,items) in g.items():
            if int(trial['effective_first_contact_count'])<=0:raise ValueError(f'No observed post-switch contact: {key}/{name}')
            scale,tc=configs[name]
            actual=[float(trial[x]) for x in ('effective_mu_min','effective_mu_max','effective_solref_min','effective_solref_max')]
            validate_effective(actual,[bm,bx,bt,bu],scale,tc)
            effective.append(dict(seed=key[0],case=key[1],policy=name,contacts=trial['effective_first_contact_count'],mu_min=actual[0],mu_max=actual[1],timeconst_min=actual[2],timeconst_max=actual[3]))
        for name in alternatives:
            alt=g[name];bv=base[2][0]['median_weighted_tangent_mm_s'];av=alt[2][0]['median_weighted_tangent_mm_s']
            pairs.append(dict(seed=key[0],case=key[1],policy=name,baseline_held=base[1]['held'],alternative_held=alt[1]['held'],
             baseline_qualified=base[1]['qualified'],alternative_qualified=alt[1]['qualified'],
             baseline_drift_mm=base[1]['max_drift_mm'],alternative_drift_mm=alt[1]['max_drift_mm'],drift_delta_mm=alt[1]['max_drift_mm']-base[1]['max_drift_mm'],
             baseline_tangent_mm_s=bv,alternative_tangent_mm_s=av,tangent_delta_mm_s=None if bv is None or av is None else av-bv,
             baseline_accel=base[1]['peak_accel'],alternative_accel=alt[1]['peak_accel'],acceleration_delta=alt[1]['peak_accel']-base[1]['peak_accel']))
    for name,rows in (('summary.csv',summary),('windows.csv',windows),('pairs.csv',pairs),('effective_contacts.csv',effective)):save(a.output_dir/name,rows)
    for name in alternatives:
        g=[x for x in pairs if x['policy']==name];d=[x['drift_delta_mm'] for x in g]
        if d:print(name,'pairs',len(g),'median drift delta',round(median(d),3),'lower',sum(x< -1e-6 for x in d),'higher',sum(x>1e-6 for x in d),'held',sum(x['alternative_held'] for x in g),'qualified',sum(x['alternative_qualified'] for x in g))
    print('Validated',len(group),'matched captures,',len(summary),'strict scores and effective contact parameters.')

if __name__=='__main__':main()
