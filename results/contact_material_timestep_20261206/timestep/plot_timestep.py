"""Plot exploratory timestep outcomes; controller cadence also changes."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
with (p/'analysis'/'pairs.csv').open(newline='',encoding='utf-8') as f:r=list(csv.DictReader(f))
labels=[f"{x['seed'][-2:]}/{x['case']}" for x in r];x=np.arange(len(r));w=.34
fig,ax=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
for shift,key,label,color in [(-w/2,'2ms','2 ms','#397ba3'),(w/2,'1ms','1 ms','#dd8643')]:
 ax[0].bar(x+shift,[float(z['drift_mm_'+key]) for z in r],w,label=label,color=color)
 ax[1].bar(x+shift,[float(z['acceleration_'+key]) for z in r],w,label=label,color=color)
for a in ax:a.set_xticks(x,labels);a.set_xlabel('Seed suffix / case');a.grid(axis='y',alpha=.2);a.set_axisbelow(True);a.legend()
ax[0].axhline(25,color='gray',ls='--');ax[0].set_ylabel('Maximum hold drift (mm)')
ax[1].axhline(4,color='gray',ls='--');ax[1].set_ylabel('Peak arm acceleration (rad/s²)')
fig.suptitle('Exploratory timestep comparison: same launch, different control cadence\nIdeal timing; not a pure numerical convergence test')
fig.savefig(p/'analysis'/'timestep_exploration.png',dpi=160)
