"""Replay captured pre-contact planner results and actuator commands for paired cuboid trials."""
import argparse
import copy
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np

from controllers.deadline_arm_filter import DeadlineArmFilter
from controllers.proximal_cushion import ProximalCushionClosure
from experiments import contact_preview, rolling_reach, shape_catch
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from experiments.proximal_cushion_study import MotionAudit,save
from scene_setup.scene import build_scene


def run_one(model,seed,case,pos,vel,profile,scale,capture=None):
    """First run records real decisions; subsequent runs replay them through first contact."""
    measured = capture is None
    if measured:
        capture={'plans':{},'controls':{},'missed':{},'schedule':{},'first_contact':None,'contact_state':None}
    original_compare=shape_catch.compare
    original_trial=rolling_reach.trial
    original_run=contact_preview.run_case
    audit=MotionAudit(model);first_state=None;calls_out=[]
    failure={'floor_s':None,'finger_gap_after_settle_s':None,'over25_after_settle_s':None}

    class RecordingTracker(DeadlineArmFilter):
        def command(self,data,plan,t):
            step=round(t/model.opt.timestep)
            if not measured and capture['first_contact'] is not None and t<=capture['first_contact']+1e-9:
                if step not in capture['controls']:raise ValueError(f'Missing recorded actuator step {step}')
                # 覆盖全部执行器的接触前命令；不把记录的未来状态输入控制器。
                data.ctrl[:]=capture['controls'][step]
                self.last_missed=capture['missed'][step]
                self.command_count+=1;self.deadline_misses+=int(self.last_missed)
                return
            super().command(data,plan,t)
            if measured:
                capture['controls'][step]=data.ctrl.copy()
                capture['missed'][step]=self.last_missed

    def compare(*args,**kwargs):
        kwargs['tracker_type']=RecordingTracker
        return original_compare(*args,**kwargs)

    def trial(*args,**kwargs):
        kwargs['hand_controller_factory']=partial(ProximalCushionClosure,scale=scale)
        make_planner=kwargs['planner_factory']
        def planner_factory(*a,**kw):
            planner=make_planner(*a,**kw);original_solve=planner.solve
            def solve(*sa,**sk):
                step=round(float(sa[3])/model.opt.timestep)
                if measured:
                    result=original_solve(*sa,**sk)
                    capture['plans'][step]=copy.deepcopy(result)
                    return result
                if step not in capture['plans']:raise ValueError(f'Missing recorded planner step {step}')
                return copy.deepcopy(capture['plans'][step])
            planner.solve=solve
            return planner
        kwargs['planner_factory']=planner_factory
        return original_trial(*args,**kwargs)

    def run(*args,**kwargs):
        if not measured:kwargs['solver_schedule']=capture['schedule']
        result,calls,trace=original_run(*args,**kwargs)
        calls_out.extend(calls)
        return result,calls,trace

    def frame(m,d,info,observer,tracker):
        nonlocal first_state
        audit.record(m,d,info,observer,tracker)
        onset=info['first_contact_s'];now=float(d.time)
        if info['floor'] and failure['floor_s'] is None:failure['floor_s']=now
        if onset is not None and now>=onset+.3-1e-9:
            if not info['finger_contact'] and failure['finger_gap_after_settle_s'] is None:
                failure['finger_gap_after_settle_s']=now
            if info['drift_mm']>25. and failure['over25_after_settle_s'] is None:
                failure['over25_after_settle_s']=now
        if first_state is None and info['first_contact_s'] is not None:
            # 首触物理步完成之后、闭指命令介入之前；保存完整广义状态和控制。
            first_state=np.concatenate((d.qpos.copy(),d.qvel.copy(),d.act.copy(),d.ctrl.copy()))

    with patch.object(shape_catch,'compare',compare),patch.object(rolling_reach,'trial',trial),patch.object(contact_preview,'run_case',run):
        result=shape_catch.simulate(model,seed,case,pos,vel,profile,'pose',record_frame=frame)
    if measured:
        capture['schedule']={round(float(c['time_s'])/model.opt.timestep):bool(c['overrun']) for c in calls_out}
        capture['first_contact']=result['first_contact_s']
        capture['contact_state']=first_state
    diff=None if measured or first_state is None or capture['contact_state'] is None else float(np.max(np.abs(first_state-capture['contact_state'])))
    result.update(scale=scale,run_kind='captured' if measured else 'replayed',
        first_state_max_abs_diff=diff,recorded_plans=len(capture['plans']),
        recorded_controls=len(capture['controls']),**failure,**audit.summary())
    return result,capture


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,required=True)
    p.add_argument('--cases',nargs='+',type=int,default=list(range(8)))
    p.add_argument('--profiles',nargs='+',choices=('normal','noisy'),default=['normal','noisy'])
    p.add_argument('--output-dir',required=True,type=Path)
    a=p.parse_args()
    if any(c not in range(8) for c in a.cases) or any(len(set(x))!=len(x) for x in (a.seeds,a.cases,a.profiles)):
        p.error('Unique seeds, cases 0-7 and profiles required')
    model=build_scene('box');center=capture_center(initial(model));rows=[]
    a.output_dir.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        for case,pos,vel,*_ in throws(center,model.opt.gravity,seed):
            if case not in a.cases:continue
            for profile in a.profiles:
                baseline,capture=run_one(model,seed,case,pos,vel,profile,1.)
                rows.append(baseline)
                print(seed,case,profile,'capture accepted',baseline['accepted'],'contact',baseline['first_contact_s'],flush=True)
                # 未应用拦截方案的试验保留在分母，但不伪造可对照的抓取条件。
                if not baseline['accepted'] or capture['first_contact'] is None:
                    save(a.output_dir/'trials.csv',rows);continue
                for scale in (1.,.85,.75):
                    result,_=run_one(model,seed,case,pos,vel,profile,scale,capture)
                    if result['first_state_max_abs_diff'] is None or result['first_state_max_abs_diff']>1e-9:
                        raise AssertionError(f'First-contact state differs: {seed} {case} {profile} {scale}: {result["first_state_max_abs_diff"]}')
                    if result['first_contact_s']!=baseline['first_contact_s'] or not result['accepted']:
                        raise AssertionError('Replay contact or acceptance differs from captured run')
                    rows.append(result)
                    print(seed,case,profile,'scale',scale,'held',result['held'],'qualified',result['qualified'],
                        'first-state difference',result['first_state_max_abs_diff'],flush=True)
                save(a.output_dir/'trials.csv',rows)


if __name__=='__main__':main()
