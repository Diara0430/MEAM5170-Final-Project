"""Watch matched fixed-arm cuboid contact trials without writing replay files."""
import argparse
import time
import numpy as np
import mujoco
import mujoco.viewer
from experiments.early_softening_fixture import run_one
from experiments.intercept_candidates import scenarios
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center
from scene_setup.scene import build_scene


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=1452);p.add_argument('--case',type=int,choices=range(12),default=4)
    p.add_argument('--policy',choices=('all','original','shadow','active'),default='all')
    p.add_argument('--speed',type=float,default=.25);p.add_argument('--headless',action='store_true');a=p.parse_args()
    if not 0<a.speed<=4:p.error('--speed must be in (0,4]')
    m=build_scene('box');center=capture_center(initial(m))
    case,_,pos,vel=next(r for r in scenarios(center,m.opt.gravity,a.seed) if r[0]==a.case)
    policies=('original','shadow','active') if a.policy=='all' else (a.policy,)
    # 需要原方案状态作基准，即使用户只观看改进方案也先运行原方案。
    order=('original',)+tuple(p for p in policies if p!='original');clips=[];reference=None
    for policy in order:
        path=[]
        def record(model,data,info):
            if round(data.time/model.opt.timestep)%max(1,round(.010/model.opt.timestep))==0:
                path.append((float(data.time),data.qpos.copy()))
        print('Running:',policy,flush=True)
        row,state=run_one(m,a.seed,case,pos,vel,policy,record_frame=record)
        if state is None:raise SystemExit('No hand contact in this fixture; try another case.')
        if reference is None:reference=state
        difference=float(np.max(np.abs(state-reference)))
        if difference>1e-9:raise RuntimeError('First-contact state mismatch')
        print(f"{policy}: held={row['held']}, qualified={row['qualified']}, "
              f"applied={row['softening_applied_steps']}, first-state difference={difference}",flush=True)
        if policy in policies:clips.append((policy,path))
    if a.headless:return
    data=mujoco.MjData(m)
    print('Fixed-arm contact fixture. Watch terminal for labels; close window to exit. No video saved.',flush=True)
    with mujoco.viewer.launch_passive(m,data) as viewer:
        while viewer.is_running():
            for policy,path in clips:
                print('Playing:',policy,flush=True)
                start=time.perf_counter();t0=path[0][0]
                for stamp,qpos in path:
                    if not viewer.is_running():return
                    deadline=start+(stamp-t0)/a.speed
                    while viewer.is_running() and time.perf_counter()<deadline:
                        time.sleep(min(.01,max(0.,deadline-time.perf_counter())))
                    if not viewer.is_running():return
                    data.qpos[:]=qpos;mujoco.mj_forward(m,data);viewer.sync()


if __name__=='__main__':main()
