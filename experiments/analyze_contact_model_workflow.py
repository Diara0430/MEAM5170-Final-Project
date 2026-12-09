"""Summarize complete paired whole-flight contact sensitivity checkpoints."""
import argparse, csv
from collections import defaultdict
from pathlib import Path
from experiments.contact_model_workflow import CASES, SETTINGS, SHAPES
from experiments.wind_profiles import mcnemar_exact


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seeds',nargs='+',type=int,required=True);a=p.parse_args()
    tasks=[(s,'none') for s in SHAPES]+[('ball','calm'),('ball','steady')]
    rows={}
    for seed in a.seeds:
        with (a.input/f'seed_{seed}.csv').open(newline='',encoding='utf-8') as f:
            for r in csv.DictReader(f):
                key=(r['task'],r['wind'],int(r['seed']),int(r['case']),r['model_setting'])
                if key in rows:raise ValueError('Duplicate key')
                rows[key]=r
    expected={(task,wind,seed,case,setting) for task,wind in tasks for seed in a.seeds for case in CASES for setting in SETTINGS}
    if set(rows)!=expected:raise ValueError(f'Incomplete grid {len(rows)}/{len(expected)}')
    summaries=[];comparisons=[]
    for task,wind in tasks:
        keys=[(task,wind,seed,case) for seed in a.seeds for case in CASES]
        for setting in SETTINGS:
            selected=[rows[(*k,setting)] for k in keys]
            for outcome in ('held','qualified'):
                vals=[int(r[outcome]) for r in selected]
                baseline=[int(rows[(*k,'baseline')][outcome]) for k in keys]
                lost=sum(x and not y for x,y in zip(baseline,vals));gained=sum(y and not x for x,y in zip(baseline,vals))
                comparisons.append(dict(task=task,wind=wind,setting=setting,outcome=outcome,n=len(vals),baseline=sum(baseline),success=sum(vals),lost=lost,gained=gained,p=mcnemar_exact(lost,gained)))
            summaries.append(dict(task=task,wind=wind,setting=setting,n=len(selected),held=sum(int(r['held']) for r in selected),qualified=sum(int(r['qualified']) for r in selected)))
    a.output.mkdir(parents=True,exist_ok=False)
    for name,content in (('summary.csv',summaries),('paired.csv',comparisons)):
        with (a.output/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(content[0]));w.writeheader();w.writerows(content)

if __name__=='__main__':main()
