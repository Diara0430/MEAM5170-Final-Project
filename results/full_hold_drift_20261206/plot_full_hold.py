"""Plot two representative recorded hold trajectories, with English labels."""
import csv
from pathlib import Path
from statistics import median
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=Path(__file__).resolve().parent
names=('index','middle','ring','thumb','palm')
fig,axes=plt.subplots(4,2,figsize=(13,11),sharex=True,constrained_layout=True)
for col,(number,title) in enumerate(((1,'Capture 1: held'),(2,'Capture 2: not held'))):
 folder=p/f'capture_{number}'
 def read(name):
  with (folder/f'original_{name}.csv').open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
 digits=read('digits');joints=read('joints');motion=read('tangential')
 td=[float(r['ms'])/1000 for r in digits];tj=[float(r['ms'])/1000 for r in joints];tm=[(float(r['ms'])+2)/1000 for r in motion]
 a=axes[:,col];a[0].plot(td,[float(r['drift_mm']) for r in digits],color='C0');a[0].axhline(25,color='C3',ls='--',label='25 mm criterion');a[0].legend(fontsize=8)
 a[1].plot(tj,[float(r['hold_rotation_deg']) if r['hold_rotation_deg'] else float('nan') for r in joints],color='C1')
 for name in ('middle','ring','palm'):
  a[2].plot(td,[float(r[name+'_normal_N']) for r in digits],label=name.title(),lw=.9)
 a[2].set_yscale('symlog',linthresh=1);a[2].set_ylim(bottom=0);a[2].legend(fontsize=8,ncol=3)
 speed=[]
 for row in motion:
  vals=[(float(row[n+'_normal_N']),float(row[n+'_tangent_weighted_m_s'])) for n in names
        if row[n+'_tangent_weighted_m_s'] not in ('',None) and float(row[n+'_normal_N'])>0]
  speed.append(float('nan') if not vals else 1000*sum(f*v for f,v in vals)/sum(f for f,v in vals))
 a[3].plot(tm,speed,color='C4',lw=.9);a[3].set_yscale('symlog',linthresh=1);a[3].set_ylim(bottom=0)
 a[0].set_title(title)
 for z in a:z.axvline(.3,color='gray',ls=':',alpha=.7);z.grid(alpha=.22);z.set_xlim(0,2.3)
for row,label in enumerate(('Maximum drift (mm)','Object rotation\nfrom hold start (deg)','Normal load (N)','Force-weighted contact\ntangent speed (mm/s)')):axes[row,0].set_ylabel(label)
for a in axes[-1]:a.set_xlabel('Time after first contact (s)')
fig.suptitle('Cuboid seed 21042 / case 0: separate measured-timing captures\nDifferent contact states; simulation forces; dotted line = hold reference')
fig.savefig(p/'analysis'/'drift_comparison.png',dpi=160)
