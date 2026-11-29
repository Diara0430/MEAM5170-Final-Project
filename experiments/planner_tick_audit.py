"""Audit whether rolling interception plans are absent, late or not yet applied."""
import argparse
from pathlib import Path
import numpy as np
from experiments.intercept_tracking import initial
from experiments.matched_proximal import run_one
from experiments.observed_long_arc import capture_center,throws
from experiments.proximal_cushion_study import save
from scene_setup.scene import build_scene


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,required=True);p.add_argument('--cases',nargs='+',type=int,required=True)
    p.add_argument('--profiles',nargs='+',choices=('normal','noisy'),default=['normal','noisy'])
    p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    if any(c not in range(8) for c in a.cases) or any(len(set(x))!=len(x) for x in (a.seeds,a.cases,a.profiles)):
        p.error('Unique seeds, cases 0-7 and profiles required')
    m=build_scene('box');center=capture_center(initial(m));trials=[];ticks=[]
    a.output_dir.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        for case,pos,vel,*_ in throws(center,m.opt.gravity,seed):
            if case not in a.cases:continue
            for profile in a.profiles:
                result,capture=run_one(m,seed,case,pos,vel,profile,1.)
                local=[]
                for step,(plan,info) in sorted(capture['plans'].items()):
                    if step not in capture['schedule']:raise ValueError('Missing solver deadline decision')
                    wall=float(info['wall_s']);missed=bool(capture['schedule'][step]);has_plan=plan is not None
                    item=dict(seed=seed,case=case,profile=profile,step=step,time_s=step*m.opt.timestep,
                        wall_ms=1000*wall,deadline_ms=20.,missed=int(missed),has_returned_plan=int(has_plan),
                        ontime_returned_plan=int(has_plan and not missed),
                        feasible_candidates=int(info.get('feasible_candidates',0)))
                    if not np.isfinite(wall) or wall<0:raise ValueError('Invalid solver timing')
                    if missed != (wall>.020):raise AssertionError('Captured deadline differs from measured solver time')
                    local.append(item);ticks.append(item)
                if len(local)!=int(result['qp_calls']) or sum(x['missed'] for x in local)!=int(result['qp_overruns']):
                    raise AssertionError('Recorded planner calls do not match trial totals')
                n_returned=sum(x['has_returned_plan'] for x in local)
                n_ontime=sum(x['ontime_returned_plan'] for x in local)
                n_feasible=sum(x['feasible_candidates']>0 for x in local)
                if int(result['accepted']):category='accepted'
                elif not local:category='no_solver_calls'
                elif not n_returned:category='no_returned_plan'
                elif not n_ontime:category='all_returned_plans_late'
                else:category='ontime_plan_not_applied'
                trials.append(dict(seed=seed,case=case,profile=profile,accepted=result['accepted'],held=result['held'],
                    first_contact_s=result['first_contact_s'],first_application_s=result.get('first_application_s'),
                    plans_applied=result['plans_applied'],qp_calls=len(local),qp_overruns=result['qp_overruns'],
                    ticks_with_feasible_candidates=n_feasible,ticks_returned_plan=n_returned,
                    ticks_ontime_returned_plan=n_ontime,category=category,
                    median_wall_ms=None if not local else float(np.median([r['wall_ms'] for r in local])),
                    p90_wall_ms=None if not local else float(np.percentile([r['wall_ms'] for r in local],90))))
                print(seed,case,profile,category,'calls',len(local),'returned',n_returned,'ontime',n_ontime,flush=True)
                save(a.output_dir/'trials.csv',trials);save(a.output_dir/'ticks.csv',ticks)


if __name__=='__main__':main()
