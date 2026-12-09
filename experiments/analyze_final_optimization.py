"""Summarize and plot the preregistered final evaluation; validate every key."""
import argparse,csv
from pathlib import Path
from experiments.final_optimization_study import SEEDS,SETTINGS,TASKS
from experiments.scanned_study import TEST,ORIGINAL
from experiments.wind_profiles import mcnemar_exact,wilson

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();rows={}
 for seed in SEEDS:
  with (a.input/f'seed_{seed}.csv').open(newline='',encoding='utf-8') as f:
   for row in csv.DictReader(f):
    key=(row['task'],row['wind'],int(row['seed']),int(row['case']),row['setting'])
    if key in rows:raise ValueError(f'Duplicate {key}')
    rows[key]=row
 expected={(task,wind,seed,case,setting) for task,wind in TASKS for seed in SEEDS for case in range(8) for setting in SETTINGS}
 if set(rows)!=expected:raise ValueError(f'Incomplete grid {len(rows)}/{len(expected)}')
 groups=[(task,[(task,wind)]) for task,wind in TASKS if task!='ball']+[(f'ball_{wind}',[('ball',wind)]) for wind in ('calm','steady','gust','strong')]
 groups += [('original_all',[(s,'none') for s in ORIGINAL]),('scanned_TEST_all',[(s,'none') for s in TEST])]
 table=[];paired=[]
 for label,tasks in groups:
  keys=[(task,wind,seed,case) for task,wind in tasks for seed in SEEDS for case in range(8)]
  for setting in SETTINGS:
   selected=[rows[(*k,setting)] for k in keys];entry=dict(group=label,setting=setting,n=len(selected))
   for outcome in ('contacted','held','qualified'):
    total=sum(int(r[outcome]) for r in selected);lo,hi=wilson(total,len(selected));entry.update({outcome:total,outcome+'_ci_low':lo,outcome+'_ci_high':hi})
   n=sum(int(r['mpc_solves']) for r in selected);entry['mpc_solves']=n
   entry['mean_process_cpu_ms']=1000*sum(float(r['mpc_process_cpu_s']) for r in selected)/n if n else ''
   entry['mean_wall_ms']=1000*sum(float(r['mpc_wall_s']) for r in selected)/n if n else ''
   table.append(entry)
  for outcome in ('held','qualified'):
   b=[int(rows[(*k,'realizable')][outcome]) for k in keys];u=[int(rows[(*k,'upper_bound')][outcome]) for k in keys]
   only_real=sum(x and not y for x,y in zip(b,u));only_upper=sum(y and not x for x,y in zip(b,u))
   paired.append(dict(group=label,outcome=outcome,n=len(keys),realizable=sum(b),upper_bound=sum(u),realizable_only=only_real,upper_only=only_upper,p_unadjusted=mcnemar_exact(only_real,only_upper)))
 a.output.mkdir(parents=True,exist_ok=False)
 for name,data in (('summary.csv',table),('paired.csv',paired)):
  with (a.output/name).open('w',newline='',encoding='utf-8') as f:
   w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 labels=['original_all','scanned_TEST_all','ball_calm','ball_steady','ball_gust','ball_strong']
 fig,ax=plt.subplots(figsize=(10,4.8));width=.36
 for j,setting in enumerate(SETTINGS):
  selected=[next(r for r in table if r['group']==g and r['setting']==setting) for g in labels]
  xs=[i+(j-.5)*width for i in range(len(labels))];heights=[r['qualified']/r['n'] for r in selected]
  bars=ax.bar(xs,heights,width,label='Realizable' if setting=='realizable' else 'Upper bound',color=('#2a78d6','#eb6834')[j])
  for bar,r in zip(bars,selected):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.015,f"{r['qualified']}/{r['n']}",ha='center',fontsize=8)
 ax.set_xticks(range(len(labels)),['Original','Scanned TEST','Ball calm','Ball steady','Ball gust','Ball strong'],rotation=20,ha='right')
 ax.set_ylabel('Qualified fraction');ax.set_ylim(0,1.12);ax.set_title('Final evaluation: qualified catches');ax.legend(frameon=False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);fig.tight_layout();fig.savefig(a.output/'qualified_comparison.png',dpi=180);plt.close(fig)
 print(f'Validated {len(rows)} complete rows; wrote {len(table)} summaries')
if __name__=='__main__':main()
