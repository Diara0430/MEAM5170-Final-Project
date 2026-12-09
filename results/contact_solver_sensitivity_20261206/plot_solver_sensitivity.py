"""Plot numerical contact-solver sensitivity; this is not controller performance."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
with (p/'analysis'/'pairs.csv').open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
g={}
for r in rows:g.setdefault((r['seed'],r['case']),{})[r['policy']]=r
keys=sorted(g);labels=[f'{s[-2:]}/{c}' for s,c in keys];x=np.arange(len(keys));width=.15
fig,ax=plt.subplots(2,1,figsize=(11,8),sharex=True,constrained_layout=True)
for offset,name,field,color in [(-2*width,'Baseline','baseline','#347ca1'),(-width,'NoSlip 1','noslip_1','#f0c15a'),(0,'NoSlip 3','noslip_3','#e99b45'),(width,'NoSlip 5','noslip_5','#d87846'),(2*width,'NoSlip 20','noslip_20','#62a778')]:
 drift=[];speed=[]
 for key in keys:
  row=g[key]['noslip_5' if field=='baseline' else field]
  drift.append(float(row['baseline_drift_mm'] if field=='baseline' else row['alternative_drift_mm']))
  speed.append(float(row['baseline_tangent_mm_s'] if field=='baseline' else row['alternative_tangent_mm_s']))
 ax[0].bar(x+offset,drift,width,label=name,color=color);ax[1].bar(x+offset,speed,width,label=name,color=color)
ax[0].axhline(25,color='gray',ls='--',label='25 mm criterion');ax[0].set_ylabel('Maximum drift (mm)');ax[0].legend(ncol=3,fontsize=8)
ax[1].set_ylabel('Median contact tangential\nspeed 0.3–1.3 s (mm/s)');ax[1].set_xticks(x,labels);ax[1].set_xlabel('Seed suffix / case')
for a in ax:a.grid(axis='y',alpha=.2);a.set_axisbelow(True)
fig.suptitle('MuJoCo contact-solver sensitivity after a matched hold state\nIdealized timing; numerical model change, not a controller improvement')
fig.savefig(p/'analysis'/'solver_sensitivity.png',dpi=160)
