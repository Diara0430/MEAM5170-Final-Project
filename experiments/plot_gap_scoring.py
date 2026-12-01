"""Visualize a scoring-boundary contact gap and object motion."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def read(path):
    with path.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    digit=read(a.case_dir/'active_digits.csv');motion=read(a.case_dir/'active_motion.csv')
    score_index=next(i for i,r in enumerate(digit) if float(r['ms'])>=300.-1e-7 and r['raw_finger_contact']=='0')
    start_index=score_index
    while start_index>0 and digit[start_index-1]['raw_finger_contact']=='0':start_index-=1
    end_index=score_index
    while end_index+1<len(digit) and digit[end_index+1]['raw_finger_contact']=='0':end_index+=1
    start=float(digit[start_index]['ms']);end=float(digit[end_index]['ms']);target=end+20.
    baseline=next(r for r in motion if abs(float(r['ms'])-start)<.01)
    position=lambda r:np.array([float(r['obj_palm_'+c+'_mm']) for c in 'xyz'])
    base=position(baseline)
    local=[r for r in motion if start-36<=float(r['ms'])<=target+30]
    drifts=[float(np.linalg.norm(position(r)-base)) for r in local]
    contacts=[r for r in digit if start-36<=float(r['ms'])<=target+30]
    fig,axes=plt.subplots(2,1,figsize=(9,5.7),sharex=True,constrained_layout=True)
    axes[0].step([float(r['ms']) for r in contacts],[int(r['raw_finger_contact']) for r in contacts],where='post',color='#24679b')
    axes[0].axvspan(start,end+2,color='#db7b2b',alpha=.18,label='Observed missing finger contact')
    axes[0].axvline(300,color='#8c4b92',ls='--',label='Hold scoring starts')
    axes[0].set_ylabel('Raw finger\ncontact');axes[0].set_ylim(-.12,1.12);axes[0].legend(loc='lower left')
    axes[1].plot([float(r['ms']) for r in local],drifts,color='#c16b1e')
    axes[1].axvline(300,color='#8c4b92',ls='--');axes[1].axvspan(start,end+2,color='#db7b2b',alpha=.18)
    target_value=next(v for r,v in zip(local,drifts) if abs(float(r['ms'])-target)<.01)
    axes[1].scatter([target],[target_value],color='#c16b1e')
    axes[1].annotate(f'{target_value:.2f} mm at {target:.0f} ms',xy=(target,target_value),xytext=(start-20,target_value),arrowprops=dict(arrowstyle='->'),fontsize=9)
    axes[1].set_ylabel(f'Object displacement from\n{start:.0f} ms, palm frame (mm)');axes[1].set_xlabel('Time after first contact (ms)')
    for ax in axes:ax.grid(alpha=.2)
    fig.suptitle('Cuboid contact loss crossing the scoring boundary')
    a.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output,dpi=160);plt.close(fig)


if __name__=='__main__':main()
