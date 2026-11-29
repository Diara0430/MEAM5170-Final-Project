"""Watch first-contact-matched cuboid finger strategies from memory, without video files."""
import argparse
import time
from unittest.mock import patch
import mujoco
import mujoco.viewer

from controllers.selective_proximal import SelectiveIndexClosure
from experiments import matched_proximal,matched_contact_audit
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center,throws
from scene_setup.scene import build_scene


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=1421);p.add_argument('--case',type=int,choices=range(8),default=1)
    p.add_argument('--profile',choices=('normal','noisy'),default='normal')
    p.add_argument('--policy',choices=('all','original','all_short','index_short'),default='all')
    p.add_argument('--speed',type=float,default=.25);p.add_argument('--headless',action='store_true');a=p.parse_args()
    if not 0<a.speed<=4:p.error('--speed must be in (0,4]')
    model=build_scene('box');center=capture_center(initial(model))
    case,pos,vel,*_=next(r for r in throws(center,model.opt.gravity,a.seed) if r[0]==a.case)
    print('Recording one pre-contact run; waiting for the arm plan...',flush=True)
    base,capture,_=matched_contact_audit.run_one(model,a.seed,case,pos,vel,a.profile,1.)
    if not base['accepted'] or capture['first_contact'] is None:
        raise SystemExit('No arm plan was accepted in this rerun. Try another case; no comparison was generated.')
    policies=('original','all_short','index_short') if a.policy=='all' else (a.policy,)
    clips=[]
    for policy in policies:
        path=[]
        class ViewerAudit(matched_contact_audit.DigitAudit):
            def record(self,m,d,info,observer,tracker):
                super().record(m,d,info,observer,tracker)
                if round(d.time/m.opt.timestep)%max(1,round(.010/m.opt.timestep))==0:
                    path.append((float(d.time),d.qpos.copy()))
        with patch.object(matched_contact_audit,'DigitAudit',ViewerAudit):
            if policy=='index_short':
                with patch.object(matched_proximal,'ProximalCushionClosure',SelectiveIndexClosure):
                    row,_,_=matched_contact_audit.run_one(model,a.seed,case,pos,vel,a.profile,.75,capture)
            else:
                row,_,_=matched_contact_audit.run_one(model,a.seed,case,pos,vel,a.profile,1. if policy=='original' else .75,capture)
        if row['first_state_max_abs_diff'] is None or row['first_state_max_abs_diff']>1e-9 or not row['accepted']:
            raise RuntimeError('First-contact replay did not match; visualization stopped')
        if not path:raise RuntimeError('No playback frames')
        print(f"{policy}: held={row['held']}, qualified={row['qualified']}, "
              f"first-state difference={row['first_state_max_abs_diff']}",flush=True)
        clips.append((policy,path))
    if a.headless:return
    data=mujoco.MjData(model)
    print('Playback cycles through policies. Watch the terminal for the current label; close the window to exit.',flush=True)
    with mujoco.viewer.launch_passive(model,data) as viewer:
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
                    data.qpos[:]=qpos;mujoco.mj_forward(model,data);viewer.sync()


if __name__=='__main__':main()
