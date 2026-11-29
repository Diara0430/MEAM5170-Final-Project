"""View matched original/shadow/active cuboid catches from memory only."""
import argparse
import time
from unittest.mock import patch
import mujoco
import mujoco.viewer

from experiments import matched_contact_audit
from experiments.early_softening_study import run_policy
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center,throws
from scene_setup.scene import build_scene


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=1431);p.add_argument('--case',type=int,choices=range(8),default=0)
    p.add_argument('--profile',choices=('normal','noisy'),default='normal')
    p.add_argument('--policy',choices=('all','original','shadow','active'),default='all')
    p.add_argument('--speed',type=float,default=.25);p.add_argument('--headless',action='store_true');a=p.parse_args()
    if not 0<a.speed<=4:p.error('--speed must be in (0,4]')
    m=build_scene('box');center=capture_center(initial(m))
    case,pos,vel,*_=next(r for r in throws(center,m.opt.gravity,a.seed) if r[0]==a.case)
    print('Recording pre-contact run; waiting for the arm plan...',flush=True)
    base,capture,_=matched_contact_audit.run_one(m,a.seed,case,pos,vel,a.profile,1.)
    if not base['accepted'] or capture['first_contact'] is None:
        raise SystemExit('No accepted arm plan in this rerun. Try another case; no comparison was generated.')
    policies=('original','shadow','active') if a.policy=='all' else (a.policy,);clips=[]
    for policy in policies:
        path=[]
        class ViewerAudit(matched_contact_audit.DigitAudit):
            def record(self,model,data,info,observer,tracker):
                super().record(model,data,info,observer,tracker)
                if round(data.time/model.opt.timestep)%max(1,round(.010/model.opt.timestep))==0:
                    path.append((float(data.time),data.qpos.copy()))
        with patch.object(matched_contact_audit,'DigitAudit',ViewerAudit):
            row,_=run_policy(m,a.seed,case,pos,vel,a.profile,policy,capture)
        if row['first_state_max_abs_diff'] is None or row['first_state_max_abs_diff']>1e-9 or not row['accepted']:
            raise RuntimeError('First-contact mismatch; playback stopped')
        if not path:raise RuntimeError('No playback frames')
        print(f"{policy}: held={row['held']}, qualified={row['qualified']}, "
              f"applied={row['softening_applied_steps']}, first-state difference={row['first_state_max_abs_diff']}",flush=True)
        clips.append((policy,path))
    if a.headless:return
    data=mujoco.MjData(m)
    print('Playback cycles through policies. Watch the terminal for labels; close the viewer to exit.',flush=True)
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
