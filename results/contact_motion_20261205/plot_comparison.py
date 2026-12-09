"""Plot two instrumented runs; contact samples are not persistent identities."""
import csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
trials=[('seed21042_rep1','Held; unqualified','C0'),('extra_21042_case0','Not held; unqualified','C3')]
fig,ax=plt.subplots(5,1,figsize=(11,12),sharex=True,constrained_layout=True)
for dirname,label,color in trials:
 d=root/dirname
 with next(d.glob('*_trace.csv')).open(encoding='utf-8',newline='') as f:frames=list(csv.DictReader(f))
 with next(d.glob('*_contact_motion.csv')).open(encoding='utf-8',newline='') as f:motion=list(csv.DictReader(f))
 row=json.loads((d/'result.json').read_text(encoding='utf-8'))['rows'][0]
 t=np.array([float(x['time_s'])-row['first_contact_s'] for x in frames])
 get=lambda key:np.array([float(x[key]) if x[key] else np.nan for x in frames])
 ax[0].plot(t,get('drift_mm'),color=color,label=label)
 ax[1].plot(t,get('rotation_from_contact_deg'),color=color)
 ax[4].plot(t,get('max_abs_arm_accel_rad_s2'),color=color)
 by=defaultdict(list)
 for x in motion:by[round(float(x['time_from_contact_s']),5)].append(x)
 mt=sorted(by);speed=[];centroid=[]
 for time in mt:
  contacts=by[time];denom=sum(float(x['normal_N']) for x in contacts)
  speed.append(1000*sum(float(x['normal_N'])*float(x['tangent_speed_m_s']) for x in contacts)/denom)
  centroid.append(sum(float(x['normal_N'])*float(x['object_contact_x_mm']) for x in contacts)/denom)
 ax[2].plot(mt,speed,color=color,lw=.9)
 ax[3].plot(mt,centroid,color=color,lw=.9)
ax[0].axhline(25,color='gray',ls='--',label='25 mm limit')
ax[0].axvline(.3,color='gray',ls=':',label='Drift reference')
ax[0].legend(loc='upper left',fontsize=8,ncol=2)
ax[2].set_yscale('symlog',linthresh=1)
ax[2].set_ylim(bottom=0)
ax[4].axhline(4,color='gray',ls='--',label='4 rad/s² limit')
ax[4].legend(loc='upper right',fontsize=8)
for a,label in zip(ax,['Max drift (mm)','Object rotation from\ncontact (deg)','Force-weighted contact\ntangent speed (mm/s)','Force-weighted contact\ncentroid, object x (mm)','Max arm acceleration\n(rad/s²)']):
 a.set_ylabel(label);a.axvline(0,color='black',lw=.7,alpha=.6);a.grid(alpha=.25);a.set_xlim(-.15,2.3)
ax[-1].set_xlabel('Time relative to first contact (s)')
fig.suptitle('Cuboid seed 21042, case 0: instrumented reruns\nSeparate live-timing trials; contact centroids do not track material points')
fig.savefig(root/'contact_motion_comparison.png',dpi=150)
