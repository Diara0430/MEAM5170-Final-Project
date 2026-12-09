"""Verify and summarize paired hold-compliance checkpoints without fitting a policy."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from experiments.hold_compliance_study import CANDIDATES, CONFIRMATION, DEVELOPMENT
from experiments.scanned_study import DEV, ORIGINAL, TEST
from experiments.wind_profiles import mcnemar_exact


def read_rows(folder, seeds, shapes, configs):
    rows={}
    for seed in seeds:
        with (folder/f'seed_{seed}.csv').open(newline='',encoding='utf-8') as f:
            for r in csv.DictReader(f):
                k=(r['shape'],int(r['seed']),int(r['scenario']),r['config'])
                if k in rows or k[0] not in shapes or k[1]!=seed or k[3] not in configs:
                    raise ValueError(f'Duplicate or unexpected observation: {k}')
                rows[k]=r
    expected={(shape,seed,case,config) for shape in shapes for seed in seeds for case in range(8) for config in configs}
    if set(rows)!=expected:
        raise ValueError(f'Incomplete study: {len(rows)} rows, expected {len(expected)}; missing {len(expected-set(rows))}')
    for shape in shapes:
        for seed in seeds:
            for case in range(8):
                group=[rows[(shape,seed,case,config)] for config in configs]
                if any(len({r[field] for r in group}) != 1 for field in ('accepted','contacted','first_contact_s')):
                    raise ValueError(f'Pre-intervention contact or admission differs: {shape}/{seed}/{case}')
    return rows


def metric(rows,key):
    values=[float(r[key]) for r in rows if r.get(key) not in ('',None)]
    return median(values) if values else None


def summarize(rows, shapes, seeds, configs):
    summaries=[];comparisons=[]
    for label,group in shapes:
        keys=[(shape,seed,case) for shape in group for seed in seeds for case in range(8)]
        baseline=[rows[(*k,'realizable')] for k in keys]
        for config in configs:
            selected=[rows[(*k,config)] for k in keys]
            item=dict(group=label,config=config,n=len(keys),held=sum(int(r['held']) for r in selected),
                qualified=sum(int(r['qualified']) for r in selected),floor=sum(r['floor_ms']!='' for r in selected),
                median_hold_load_N=metric(selected,'hold_load_median_N'),
                median_palm_relative_speed_mm_s=metric(selected,'hold_slip_median_mm_s'))
            for digit in ('index','middle','ring','thumb','palm'):
                item[digit+'_normal_N']=metric(selected,'hold_'+digit+'_normal_N')
                item[digit+'_friction_ratio']=metric(selected,'hold_'+digit+'_friction_ratio')
            summaries.append(item)
            if config=='realizable':continue
            for outcome in ('held','qualified'):
                lost=sum(int(a[outcome])>int(b[outcome]) for a,b in zip(baseline,selected))
                gained=sum(int(b[outcome])>int(a[outcome]) for a,b in zip(baseline,selected))
                comparisons.append(dict(group=label,config=config,outcome=outcome,n=len(keys),
                    baseline_only=lost,candidate_only=gained,p_exact=mcnemar_exact(lost,gained)))
    return summaries,comparisons


def write(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=('development','confirmation'),required=True)
    p.add_argument('--candidate',choices=CANDIDATES);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.phase=='development':seeds=DEVELOPMENT;groups=(('dev',DEV),('original',ORIGINAL));configs=('realizable',*CANDIDATES)
    else:
        if not a.candidate:p.error('confirmation requires the frozen candidate')
        seeds=CONFIRMATION;groups=(('test',TEST),('original',ORIGINAL));configs=('realizable',a.candidate)
    rows=read_rows(a.input,seeds,sum((g for _,g in groups),()),configs)
    summaries,comparisons=summarize(rows,groups,seeds,configs)
    a.output.mkdir(parents=True,exist_ok=False);write(a.output/'summary.csv',summaries);write(a.output/'paired.csv',comparisons)
    if a.phase=='development':
        by={r['config']:r for r in summaries if r['group']=='dev'};base=by['realizable']
        choice='hold_g75_t300'
        passed=by[choice]['held']>=base['held'] and by[choice]['qualified']>=base['qualified']
        (a.output/'choice.json').write_text(json.dumps(dict(candidate=choice,passed_dev_screen=passed),indent=2)+'\n')
        print('predeclared candidate',choice,'passes development screen',passed)
    for row in summaries:print(row)


if __name__=='__main__':main()
