"""Analyze paired predictive-window trials, rejecting incomplete grids."""
import argparse,csv
from pathlib import Path
from experiments.hold_compliance_study import DEVELOPMENT
from experiments.predictive_window_study import CONFIRM
from experiments.scanned_study import DEV,TEST,ORIGINAL
from experiments.wind_profiles import mcnemar_exact

def read(p):
 with p.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--phase',choices=('development','confirmation'),required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--baseline',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 seeds=DEVELOPMENT if a.phase=='development' else CONFIRM;shapes=(DEV if a.phase=='development' else TEST)+ORIGINAL
 allrows={}
 for seed in seeds:
  candidate=read(a.input/f'seed_{seed}.csv')
  if a.phase=='development':
   if a.baseline is None:raise ValueError('Development requires baseline directory')
   base=[dict(seed=r['seed'],shape=r['shape'],case=r['scenario'],config='baseline',held=r['held'],qualified=r['qualified']) for r in read(a.baseline/f'seed_{seed}.csv') if r['config']=='realizable' and r['shape'] in shapes]
   candidate+=base
  for r in candidate:
   key=(r['shape'],int(r['seed']),int(r['case']),r['config'])
   if key in allrows:raise ValueError(f'Duplicate {key}')
   allrows[key]=r
 expected={(shape,seed,case,cfg) for shape in shapes for seed in seeds for case in range(8) for cfg in ('baseline','window')}
 if set(allrows)!=expected:raise ValueError(f'Incomplete rows: {len(allrows)}/{len(expected)}')
 summary=[]
 for group,objects in (('scanned',DEV if a.phase=='development' else TEST),('original',ORIGINAL)):
  for outcome in ('held','qualified'):
   b=[];w=[]
   for shape in objects:
    for seed in seeds:
     for case in range(8):
      key=(shape,seed,case);b.append(int(allrows[(*key,'baseline')][outcome]));w.append(int(allrows[(*key,'window')][outcome]))
   lost=sum(x and not y for x,y in zip(b,w));gained=sum(y and not x for x,y in zip(b,w))
   summary.append(dict(group=group,outcome=outcome,n=len(b),baseline=sum(b),window=sum(w),lost=lost,gained=gained,p_unadjusted=mcnemar_exact(lost,gained)))
 a.output.mkdir(parents=True,exist_ok=False)
 with (a.output/'paired.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
 print(summary)
if __name__=='__main__':main()
