"""Summarize complete, paired hold-compliance ball confirmations."""
import argparse
import csv
from pathlib import Path
from statistics import median
from experiments.hold_compliance_study import CANDIDATES, CONFIRMATION
from experiments.wind_profiles import mcnemar_exact


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--candidate',choices=CANDIDATES,required=True)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    rows={}
    for seed in CONFIRMATION:
        with (a.input/f'ball_{seed}.csv').open(newline='',encoding='utf-8') as f:
            for row in csv.DictReader(f):
                key=(int(row['seed']),int(row['case']),row['wind'],row['config'])
                if key in rows:raise ValueError(f'Duplicate trial {key}')
                rows[key]=row
    keys={(s,c,w,k) for s in CONFIRMATION for c in range(8) for w in ('calm','steady','gust') for k in ('realizable',a.candidate)}
    if set(rows)!=keys:raise ValueError(f'Incomplete or unexpected ball data: {len(rows)}/{len(keys)}')
    for seed in CONFIRMATION:
        for case in range(8):
            for wind in ('calm','steady','gust'):
                matched=[rows[(seed,case,wind,config)] for config in ('realizable',a.candidate)]
                if any(len({r[field] for r in matched}) != 1 for field in ('accepted','contacted','first_contact_s')):
                    raise ValueError(f'Pre-intervention mismatch {seed}/{case}/{wind}')
    summaries=[];pairs=[]
    for wind in ('calm','steady','gust'):
        grouped={config:[rows[(s,c,wind,config)] for s in CONFIRMATION for c in range(8)] for config in ('realizable',a.candidate)}
        for config,selected in grouped.items():
            def med(k):
                v=[float(x[k]) for x in selected if x[k]!=''];return median(v) if v else None
            summaries.append(dict(wind=wind,config=config,n=len(selected),held=sum(int(x['held']) for x in selected),
                qualified=sum(int(x['qualified']) for x in selected),floor=sum(x['floor_ms']!='' for x in selected),
                hold_normal_N=med('hold_load_median_N'),palm_relative_speed_mm_s=med('hold_slip_median_mm_s')))
        for outcome in ('held','qualified'):
            a0,b=grouped['realizable'],grouped[a.candidate]
            lost=sum(int(x[outcome])>int(y[outcome]) for x,y in zip(a0,b));gained=sum(int(y[outcome])>int(x[outcome]) for x,y in zip(a0,b))
            pairs.append(dict(wind=wind,outcome=outcome,n=len(a0),baseline_only=lost,candidate_only=gained,p_exact=mcnemar_exact(lost,gained)))
    a.output.mkdir(parents=True,exist_ok=False)
    for name,data in (('ball_summary.csv',summaries),('ball_paired.csv',pairs)):
        with (a.output/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    for row in summaries:print(row)


if __name__=='__main__':main()
