"""Create English timeline figures from instrumented presentation traces."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
for seed,case in [(21041,0),(21042,0),(21045,1)]:
 stem=f'box_{seed}_case{case}'
 with (p/(stem+'_trace.csv')).open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
 result=json.loads((p/(stem+'_result.json')).read_text(encoding='utf-8'))['rows'][0]
 onset=float(result['first_contact_s'])
 t=np.array([float(x['time_s'])-onset for x in rows])
 def col(name):return np.array([float(x[name]) if x[name] not in ('',None) else np.nan for x in rows])
 fig,ax=plt.subplots(6,1,figsize=(11,14),sharex=True,constrained_layout=True)
 fig.suptitle(f'Cuboid seed {seed}, case {case} | held={result["held"]}, qualified={result["qualified"]}\nInstrumented rerun; time zero = first hand contact',fontsize=13)
 ax[0].plot(t,col('drift_mm'),color='C0',label='Recorded max drift')
 ax[0].axhline(25,color='C3',ls='--',label='25 mm limit')
 ax[0].axvline(.3,color='gray',ls=':',label='Drift reference begins')
 ax[0].set_ylabel('Drift (mm)');ax[0].legend(loc='upper left',fontsize=8)
 ax[1].plot(t,col('rotation_from_contact_deg'),color='C1');ax[1].set_ylabel('Object rotation\nfrom contact (deg)')
 ax[2].plot(t,col('normal_N'),label='Sum of normal magnitudes',color='C2')
 ax[2].plot(t,col('tangential_N'),label='Sum of tangent magnitudes',color='C4',alpha=.7)
 ax[2].set_yscale('symlog',linthresh=1);ax[2].set_ylabel('Contact force (N)');ax[2].legend(loc='upper right',fontsize=8)
 ax[3].plot(t,col('max_contact_friction_ratio'),color='C5',lw=.8)
 ax[3].axhline(1,color='gray',ls='--');ax[3].set_ylabel('Max contact\n|Ft| / (mu Fn)')
 ax[4].plot(t,col('max_abs_arm_accel_rad_s2'),color='C6',lw=.9,label='Maximum across joints')
 ax[4].axhline(4,color='C3',ls='--',label='4 rad/s² limit')
 ax[4].set_ylabel('Arm acceleration\n(rad/s²)');ax[4].legend(loc='upper right',fontsize=8)
 for i in (1,5,9):ax[5].plot(t,col(f'finger_joint_{i}_rad'),label=f'Joint {i}',lw=1)
 ax[5].set_ylabel('Finger joint\nposition (rad)');ax[5].legend(loc='upper right',fontsize=8,ncol=3)
 ax[-1].set_xlabel('Time relative to first contact (s)')
 for a in ax:a.axvline(0,color='black',lw=.7,alpha=.6);a.grid(alpha=.22);a.set_xlim(-.55,2.31)
 fig.savefig(p/(stem+'_timeline.png'),dpi=150);plt.close(fig)
 print('Wrote',stem+'_timeline.png')
