"""Create an English summary figure from completed confirmation results."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
directory = ROOT/'runs/mobile_integration/confirmation'
with (directory/'summary.csv').open(newline='',encoding='utf-8') as f:
    rows=list(csv.DictReader(f))
profiles=('calm','steady','gust','strong')
policies=tuple(dict.fromkeys(r['policy'] for r in rows))
if len(policies)!=2:
    raise ValueError('The confirmation figure expects two policies')
fig,axes=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
width=.35
for ax,outcome,title in zip(axes,('held','qualified'),('Held until release','Seven-joint qualified')):
    x=np.arange(len(profiles))
    for i,policy in enumerate(policies):
        vals=[next(int(r[outcome]) for r in rows if r['profile']==p and r['policy']==policy) for p in profiles]
        bars=ax.bar(x+(i-.5)*width,vals,width,label=policy)
        ax.bar_label(bars,padding=2,fontsize=9)
    ax.set_xticks(x,profiles);ax.set_title(title);ax.set_ylim(0,40)
    ax.set_ylabel('Successful scheduled slots (out of 36)')
    ax.grid(axis='y',alpha=.22)
axes[0].legend(title='Policy')
fig.suptitle('Mobile catcher: independent confirmation cohort')
fig.tight_layout()
output=ROOT/'results/mobile_integration/confirmation_outcomes.png'
output.parent.mkdir(parents=True,exist_ok=True)
fig.savefig(output,dpi=170)
