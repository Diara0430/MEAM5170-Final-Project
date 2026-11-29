"""Summarize captured 20 ms planner deadline and returned-plan diagnostics."""
import argparse
import csv
from collections import Counter
from pathlib import Path
import numpy as np
from experiments.proximal_cushion_study import save


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    with (a.runs/'trials.csv').open(encoding='utf-8-sig',newline='') as f:trials=list(csv.DictReader(f))
    with (a.runs/'ticks.csv').open(encoding='utf-8-sig',newline='') as f:ticks=list(csv.DictReader(f))
    summary=[]
    for profile in sorted({r['profile'] for r in trials}):
        tr=[r for r in trials if r['profile']==profile];tt=[r for r in ticks if r['profile']==profile]
        counts=Counter(r['category'] for r in tr);times=[float(r['wall_ms']) for r in tt]
        returned=[r for r in tt if int(r['has_returned_plan'])]
        summary.append(dict(profile=profile,launches=len(tr),accepted=counts['accepted'],
            no_solver_calls=counts['no_solver_calls'],no_returned_plan=counts['no_returned_plan'],
            all_returned_plans_late=counts['all_returned_plans_late'],ontime_plan_not_applied=counts['ontime_plan_not_applied'],
            planner_ticks=len(tt),ticks_over_20ms=sum(int(r['missed']) for r in tt),
            ticks_with_feasible_candidates=sum(int(r['feasible_candidates'])>0 for r in tt),
            ticks_returned_plan=len(returned),returned_plan_ticks_late=sum(int(r['missed']) for r in returned),
            returned_plan_ticks_ontime=sum(not int(r['missed']) for r in returned),
            median_wall_ms=None if not times else float(np.median(times)),
            p90_wall_ms=None if not times else float(np.percentile(times,90))))
    a.output_dir.mkdir(parents=True,exist_ok=True);save(a.output_dir/'summary.csv',summary)
    if ticks:
        import matplotlib.pyplot as plt
        profiles=[r['profile'] for r in summary];fig,axes=plt.subplots(1,2,figsize=(9,4),constrained_layout=True)
        times=[[float(r['wall_ms']) for r in ticks if r['profile']==profile] for profile in profiles]
        axes[0].boxplot(times,showfliers=False)
        axes[0].set_xticks(range(1,len(profiles)+1),[x.title() for x in profiles])
        axes[0].axhline(20,color='red',linestyle='--',label='20 ms deadline')
        axes[0].set_ylabel('Reported planner solve time (ms)');axes[0].set_title('Per-tick solve time');axes[0].legend(fontsize=8)
        x=np.arange(len(profiles));width=.36
        axes[1].bar(x-width/2,[r['returned_plan_ticks_ontime'] for r in summary],width,label='On time')
        axes[1].bar(x+width/2,[r['returned_plan_ticks_late'] for r in summary],width,label='Late')
        axes[1].set_xticks(x,[x.title() for x in profiles]);axes[1].set_ylabel('Returned-plan ticks');axes[1].set_title('Returned plans by deadline');axes[1].legend(fontsize=8)
        for ax in axes:ax.grid(axis='y',alpha=.2)
        fig.suptitle('Rolling planner timing: sampled trials, not hardware certification')
        fig.savefig(a.output_dir/'summary.png',dpi=160);plt.close(fig)
    for row in summary:print(row,flush=True)


if __name__=='__main__':main()
