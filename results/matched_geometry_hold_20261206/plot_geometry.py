"""Plot matched geometry-support pairs from this archived result directory."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
with (p/'analysis'/'pairs.csv').open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
labels=[f"{r['seed'][-2:]}/{r['case']}" for r in rows];x=np.arange(len(rows));w=.37
fig,axes=plt.subplots(3,1,figsize=(11,9),sharex=True,constrained_layout=True)
for ax,orig,active,label in [(axes[0],'original_drift_mm','active_drift_mm','Maximum drift (mm)'),
                             (axes[1],'original_tangent_mm_s','active_tangent_mm_s','Median tangential speed\n0.3–1.3 s (mm/s)'),
                             (axes[2],'original_accel','active_accel','Peak arm acceleration\n(rad/s²)')]:
 ax.bar(x-w/2,[float(r[orig]) for r in rows],w,label='Original',color='#317da5')
 ax.bar(x+w/2,[float(r[active]) for r in rows],w,label='Geometry assist',color='#e58d43')
 ax.set_ylabel(label);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
axes[0].axhline(25,ls='--',color='gray',label='25 mm criterion');axes[0].legend(ncol=3,fontsize=8)
axes[2].axhline(4,ls='--',color='gray',label='4 rad/s² criterion');axes[2].legend(ncol=3,fontsize=8)
for i,r in enumerate(rows):
 axes[0].annotate('ON' if int(r['delivered_steps']) else 'OFF',(x[i]+w/2,float(r['active_drift_mm'])),xytext=(0,4),textcoords='offset points',ha='center',fontsize=8)
axes[-1].set_xticks(x,labels);axes[-1].set_xlabel('Seed suffix / case (ON = assist delivered a command)')
fig.suptitle('First-contact-matched cuboid trials: original vs geometry assist\nMeasured timing; simulation values; eight selected conditions')
fig.savefig(p/'analysis'/'geometry_comparison.png',dpi=160)
