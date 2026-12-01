"""Plot the selected paired catch from archived simulator diagnostics."""
import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt


def read(path):
    with path.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True,constrained_layout=True)
    inset=axes[2].inset_axes([.59,.18,.37,.72])
    for policy,color in (('original','#24679b'),('active','#dd8040')):
        state=read(a.case_dir/(policy+'_motion.csv'));digit=read(a.case_dir/(policy+'_digits.csv'))
        times=[float(r['ms']) for r in state]
        axes[0].plot(times,[float(r['drift_mm']) for r in state],label=policy.title(),color=color)
        angles=[float(r['hold_rotation_deg']) if r['hold_rotation_deg'] not in ('','None') else float('nan') for r in state]
        axes[1].plot(times,angles,label=policy.title(),color=color)
        axes[2].step([float(r['ms']) for r in digit],[int(r['raw_finger_contact']) for r in digit],where='post',
                     label=policy.title(),color=color,alpha=.8)
        local=[r for r in digit if 270<=float(r['ms'])<=330]
        inset.step([float(r['ms']) for r in local],[int(r['raw_finger_contact']) for r in local],where='post',color=color)
    axes[0].axhline(25,color='gray',ls='--',lw=1,label='Hold drift limit')
    axes[0].set_ylabel('Maximum hold\ndrift (mm)')
    axes[1].set_ylabel('Relative rotation\nchange (deg)')
    axes[2].set_ylabel('Raw finger\ncontact')
    axes[2].set_xlabel('Time after first contact (ms)')
    axes[2].set_ylim(-.12,1.12)
    inset.axvline(300,color='gray',ls='--',lw=.8);inset.set_xlim(270,330);inset.set_ylim(-.15,1.15)
    inset.set_title('Hold begins at 300 ms',fontsize=8);inset.tick_params(labelsize=7);inset.grid(alpha=.2)
    for ax in axes:ax.grid(alpha=.2);ax.legend(loc='upper left')
    fig.suptitle('Matched cuboid catch: hold scoring and motion')
    a.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output,dpi=160);plt.close(fig)


if __name__=='__main__':main()
