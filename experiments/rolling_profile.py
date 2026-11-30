"""Profile rolling MPC phases on captured states without changing its implementation."""
import argparse
import copy
import time
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from controllers.catching_mpc import CatchingMPC
from experiments.intercept_tracking import initial
from experiments.matched_proximal import run_one
from experiments.observed_long_arc import capture_center,throws
from experiments.proximal_cushion_study import save
from scene_setup.scene import build_scene


def plan_signature(plan):
    if plan is None:return None
    return np.r_[plan.observation_time,plan.intercept_time,plan.point,plan.palm_rotation.ravel(),
                 plan.q0,plan.v0,plan.first,plan.second,plan.match_fraction,plan.incoming_speed]


def collect(model,seed,case,pos,vel,profile):
    """Capture a few real solver inputs; instrumented live timing is not a benchmark."""
    snapshots=[];original=CatchingMPC.solve
    def wrapped(self,data,p,v,now,previous,durations=None,**kwargs):
        # 捕获 0.2 秒间隔的部分真实输入；只作离线分析，不改变规划函数的返回值。
        tick=round(now/.020)
        chosen=(tick%10==0 and len(snapshots)<4 and self.contact_selector is None and self.velocity_selection is None)
        snap=None
        if chosen:
            state=mujoco.MjData(model);mujoco.mj_copyData(state,model,data)
            snap=dict(state=state,p=np.array(p,copy=True),v=np.array(v,copy=True),now=float(now),
                previous=copy.deepcopy(previous),durations=copy.deepcopy(durations),kwargs=copy.deepcopy(kwargs),
                match=self.match,acceleration_limit=self.acceleration_limit,follow_through=copy.deepcopy(self.follow_through),
                approach=copy.deepcopy(self.approach),speed_limit=self.planning_speed_limit,
                orientation_tolerance=self.orientation_tolerance,orientation=self.orientation.copy(),
                last_solution=None if self.last_solution is None else self.last_solution.copy())
        plan,info=original(self,data,p,v,now,previous,durations=durations,**kwargs)
        if snap is not None:
            snap['live_plan']=plan_signature(plan);snap['live_feasible']=info['feasible_candidates'];snapshots.append(snap)
        return plan,info
    with patch.object(CatchingMPC,'solve',wrapped):
        result,_=run_one(model,seed,case,pos,vel,profile,1.)
    return result,snapshots


def profile_snapshot(model,snapshot,repeats):
    original_forward=mujoco.mj_forward
    planner=CatchingMPC(model,snapshot['state'],snapshot['match'],acceleration_limit=snapshot['acceleration_limit'],
        follow_through=copy.deepcopy(snapshot['follow_through']),approach=copy.deepcopy(snapshot['approach']),
        planning_speed_limit=snapshot['speed_limit'],orientation_tolerance=snapshot['orientation_tolerance'])
    planner.orientation=snapshot['orientation'].copy()
    real_setup=planner._setup_qp_solver
    state=snapshot['state'];before=np.r_[state.qpos,state.qvel,state.ctrl,state.qacc_warmstart].copy()
    rows=[]
    for repeat in range(repeats):
        timer=dict(setup_s=0.,solve_s=0.,warm_s=0.,forward_s=0.,setup_calls=0,solve_calls=0,forward_calls=0,iterations=0)
        def setup(*args,**kwargs):
            start=time.perf_counter();solver=real_setup(*args,**kwargs);timer['setup_s']+=time.perf_counter()-start;timer['setup_calls']+=1
            solve=solver.solve;warm=solver.warm_start
            def timed_solve(*a,**k):
                start=time.perf_counter();result=solve(*a,**k);timer['solve_s']+=time.perf_counter()-start
                timer['solve_calls']+=1;timer['iterations']+=int(result.info.iter);return result
            def timed_warm(*a,**k):
                start=time.perf_counter();result=warm(*a,**k);timer['warm_s']+=time.perf_counter()-start;return result
            solver.solve=timed_solve;solver.warm_start=timed_warm
            return solver
        def forward(*args,**kwargs):
            start=time.perf_counter();result=original_forward(*args,**kwargs)
            timer['forward_s']+=time.perf_counter()-start;timer['forward_calls']+=1;return result
        planner.last_solution=None if snapshot['last_solution'] is None else snapshot['last_solution'].copy()
        with patch.object(planner,'_setup_qp_solver',setup),patch.object(mujoco,'mj_forward',forward):
            plan,info=planner.solve(state,snapshot['p'],snapshot['v'],snapshot['now'],snapshot['previous'],
                                    durations=snapshot['durations'],**snapshot['kwargs'])
        if not np.array_equal(before,np.r_[state.qpos,state.qvel,state.ctrl,state.qacc_warmstart]):
            raise AssertionError('Offline profile changed captured MuJoCo state')
        live=snapshot['live_plan'];current=plan_signature(plan)
        equal=(live is None and current is None) or (live is not None and current is not None and
                                                     np.allclose(live,current,rtol=0.,atol=1e-7))
        equal=bool(equal and info['feasible_candidates']==snapshot['live_feasible'])
        measured=float(info['wall_s']);accounted=sum(timer[k] for k in ('setup_s','solve_s','warm_s','forward_s'))
        if accounted>measured+1e-6:raise AssertionError('Overlapping profile timers')
        rows.append(dict(repeat=repeat,identical_plan=int(equal),feasible_candidates=info['feasible_candidates'],
            total_ms=1000*measured,qp_setup_ms=1000*timer['setup_s'],qp_solve_ms=1000*timer['solve_s'],
            warm_start_ms=1000*timer['warm_s'],mj_forward_ms=1000*timer['forward_s'],
            other_ms=1000*max(0.,measured-accounted),qp_setup_calls=timer['setup_calls'],
            qp_solve_calls=timer['solve_calls'],mj_forward_calls=timer['forward_calls'],osqp_iterations=timer['iterations']))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,required=True);p.add_argument('--cases',nargs='+',type=int,required=True)
    p.add_argument('--profiles',nargs='+',choices=('normal','noisy'),default=['normal','noisy'])
    p.add_argument('--repeats',type=int,default=3);p.add_argument('--output-dir',required=True,type=Path);a=p.parse_args()
    if not 1<=a.repeats<=20 or any(c not in range(8) for c in a.cases) or any(len(set(x))!=len(x) for x in (a.seeds,a.cases,a.profiles)):
        p.error('Unique seeds/cases/profiles, cases 0-7 and 1-20 repeats required')
    model=build_scene('box');center=capture_center(initial(model));runs=[];profiles=[];snapshots=[]
    a.output_dir.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        for case,pos,vel,*_ in throws(center,model.opt.gravity,seed):
            if case not in a.cases:continue
            for profile in a.profiles:
                result,captured=collect(model,seed,case,pos,vel,profile)
                runs.append(dict(seed=seed,case=case,profile=profile,accepted=result['accepted'],held=result['held'],
                                 qp_calls=result['qp_calls'],qp_overruns=result['qp_overruns'],snapshots=len(captured)))
                snapshots.extend((seed,case,profile,i,s) for i,s in enumerate(captured))
                print(seed,case,profile,'snapshots',len(captured),'accepted',result['accepted'],flush=True)
    # 所有在线运行先完成；之后离线重做完全相同的基础 MPC 求解。
    for seed,case,profile,i,snapshot in snapshots:
        for row in profile_snapshot(model,snapshot,a.repeats):
            profiles.append(dict(seed=seed,case=case,profile=profile,snapshot=i,time_s=snapshot['now'],**row))
    save(a.output_dir/'runs.csv',runs);save(a.output_dir/'profiles.csv',profiles)
    usable=[r for r in profiles if r['identical_plan']]
    summary=[]
    for name in ('total_ms','qp_setup_ms','qp_solve_ms','warm_start_ms','mj_forward_ms','other_ms'):
        values=[r[name] for r in usable]
        if values:summary.append(dict(component=name,matched_repeats=len(values),matched_snapshots=len({(r['seed'],r['case'],r['profile'],r['snapshot']) for r in usable}),
            median_ms=float(np.median(values)),p90_ms=float(np.percentile(values,90)),mean_ms=float(np.mean(values))))
    save(a.output_dir/'summary.csv',summary)
    if summary:
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(8,4),constrained_layout=True)
        parts=[r for r in summary if r['component']!='total_ms']
        ax.bar([r['component'].replace('_ms','').replace('_',' ').title() for r in parts],[r['mean_ms'] for r in parts])
        ax.set_ylabel('Mean time per offline solve (ms)');ax.set_title('Instrumented matched-state planner phases')
        ax.grid(axis='y',alpha=.2);fig.savefig(a.output_dir/'summary.png',dpi=160);plt.close(fig)
    print('Snapshots:',len(snapshots),'profiled:',len(profiles),'matching:',len(usable),flush=True)
    for item in summary:print(item,flush=True)


if __name__=='__main__':main()
