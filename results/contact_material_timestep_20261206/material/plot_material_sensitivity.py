"""Plot paired post-contact material sensitivity from archived data."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
with (p/'analysis'/'pairs.csv').open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
g={}
for r in rows:g.setdefault((r['seed'],r['case']),{})[r['policy']]=r
fig,axes=plt.subplots(1,2,figsize=(11,5),sharey=True,constrained_layout=True)
colors=plt.get_cmap('tab10').colors
for i,key in enumerate(sorted(g)):
 d=g[key];base=float(d['friction_075']['baseline_drift_mm']);label=f'{key[0][-2:]}/{key[1]}'
 axes[0].plot([.75,1,1.25],[float(d['friction_075']['alternative_drift_mm']),base,float(d['friction_125']['alternative_drift_mm'])],marker='o',color=colors[i],label=label)
 axes[1].plot([12,20,30],[float(d['timeconst_012']['alternative_drift_mm']),base,float(d['timeconst_030']['alternative_drift_mm'])],marker='o',color=colors[i])
for a in axes:a.axhline(25,ls='--',color='gray',label='25 mm criterion' if a==axes[0] else None);a.grid(alpha=.25);a.set_ylim(bottom=0)
axes[0].set_title('Tangential friction scaling');axes[0].set_xlabel('Scale of object and hand friction')
axes[1].set_title('Contact time constant');axes[1].set_xlabel('Time constant (ms)')
axes[0].set_ylabel('Maximum hold drift (mm)');axes[0].legend(ncol=3,fontsize=8,title='Seed suffix / case')
fig.suptitle('Post-contact material sensitivity from matched hold states\nIdeal timing; parameter switch at +0.3 s; simulated values')
fig.savefig(p/'analysis'/'material_sensitivity.png',dpi=160)
