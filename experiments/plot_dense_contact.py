"""Plot observed middle-contact motion over the later 400 ms window."""
import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    with args.input.open(newline='',encoding='utf-8-sig') as f:
        rows=[r for r in csv.DictReader(f) if r['group']=='middle' and r['window']=='later400'
              and r['policy'] in ('shadow','active')]
    cases=sorted({(r['seed'],r['shape'],r['case']) for r in rows})
    fig,ax=plt.subplots(figsize=(8,4.8),constrained_layout=True)
    x=np.arange(len(cases));width=.34
    for offset,policy,color in ((-width/2,'shadow','#28678e'),(width/2,'active','#cc7937')):
        values=[]
        for key in cases:
            row=next(r for r in rows if (r['seed'],r['shape'],r['case'])==key and r['policy']==policy)
            values.append(float(row['weighted_tangent_exposure_mm']))
        bars=ax.bar(x+offset,values,width,label=policy.title(),color=color)
        ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=9)
    ax.set_xticks(x,[f'{shape.title()} {seed}/{case}' for seed,shape,case in cases])
    ax.set_ylabel('Force-weighted tangential-motion integral (mm)')
    fig.suptitle('Middle-finger contact after wrist selection')
    ax.set_title('200–600 ms after selection; loaded steps only',fontsize=10,pad=10)
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.legend()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,dpi=160);plt.close(fig)


if __name__=='__main__':main()
