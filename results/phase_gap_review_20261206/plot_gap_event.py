"""Plot recorded contact gap and object displacement, without resimulation."""
from pathlib import Path
import csv, math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
fig,ax=plt.subplots(4,1,figsize=(10,9),sharex=True,constrained_layout=True)
for policy,color,style in [('original','#2473a6','--'),('active','#d65434','-')]:
 with (p/'event'/f'{policy}_digit.csv').open(newline='',encoding='utf-8') as f:d=list(csv.DictReader(f))
 with (p/'event'/f'{policy}_joints.csv').open(newline='',encoding='utf-8') as f:j=list(csv.DictReader(f))
 d=[r for r in d if 520<=float(r['ms'])<=784];j=[r for r in j if 520<=float(r['ms'])<=784]
 t=[float(r['ms']) for r in d];tj=[float(r['ms']) for r in j]
 ax[0].step(t,[int(r['raw_finger_contact']) for r in d],where='post',color=color,linestyle=style,label=policy.title())
 ref=next(r for r in j if abs(float(r['ms'])-580)<1e-6)
 pos=lambda r:[float(r['obj_palm_'+c+'_mm']) for c in 'xyz']
 ax[1].plot(tj,[math.dist(pos(ref),pos(r)) for r in j],color=color,linestyle=style)
 ax[2].plot(t,[float(r['palm_normal_N']) for r in d],color=color,linestyle=style,label=policy.title()+' palm')
 ax[2].plot(t,[sum(float(r[k+'_normal_N']) for k in ('index','middle','ring','thumb')) for r in d],color=color,alpha=.55,linestyle=':',label=policy.title()+' fingers')
 ax[3].plot(tj,[float(r['middle_q_rad']) for r in j],color=color,linestyle=style)
for a in ax:a.axvspan(580,584,color='#e6b650',alpha=.25);a.grid(alpha=.22)
ax[0].set_yticks([0,1],['No','Yes']);ax[0].set_ylabel('Finger contact');ax[0].legend(ncol=2)
ax[1].set_ylabel('Object-palm displacement\nfrom 580 ms (mm)')
ax[2].set_ylabel('Normal load (N)');ax[2].legend(ncol=2,fontsize=8)
ax[3].set_ylabel('Middle joint\nposition (rad)');ax[3].set_xlabel('Time after first hand contact (ms)')
fig.suptitle('Seed 21041, case 1: recorded 4 ms finger-contact gap\nMatched first contact; idealized timing; simulator values')
fig.savefig(p/'contact_gap_detail.png',dpi=160)
