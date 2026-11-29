"""Re-run and view a cuboid proximal-finger and cushioning strategy in memory."""
import argparse
import time
import mujoco
import mujoco.viewer
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from experiments.proximal_cushion_study import VARIANTS,run_one
from scene_setup.scene import build_scene


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=1391);p.add_argument('--case',type=int,choices=range(8),default=0)
    p.add_argument('--profile',choices=('normal','noisy'),default='normal')
    p.add_argument('--variant',choices=VARIANTS,default='shorter')
    p.add_argument('--speed',type=float,default=.25);p.add_argument('--once',action='store_true')
    p.add_argument('--headless',action='store_true');a=p.parse_args()
    if not 0<a.speed<=4:p.error('--speed must be in (0,4]')
    model=build_scene('box');center=capture_center(initial(model));frames=[]
    case,pos,vel,*_=next(r for r in throws(center,model.opt.gravity,a.seed) if r[0]==a.case)
    stride=max(1,round(.010/model.opt.timestep))
    def record(m,d,info,observer,tracker):
        # 仅保存在内存，关闭窗口后释放，不生成回放文件。
        if round(d.time/m.opt.timestep)%stride==0:frames.append((float(d.time),d.qpos.copy()))
    print('Running simulation; viewer opens after completion...',flush=True)
    row=run_one(model,a.seed,case,pos,vel,a.profile,a.variant,record_frame=record)
    print(f"variant={a.variant} accepted={row['accepted']} held={row['held']} qualified={row['qualified']} "
          f"rebound_80_200_m_s={row['rebound_80_200_m_s']} retreat_mm={row['palm_retreat_200_mm']}",flush=True)
    if not frames:raise RuntimeError('Simulation produced no playback frames')
    if a.headless:return
    data=mujoco.MjData(model)
    print('Close the viewer to exit. No video file is saved.',flush=True)
    with mujoco.viewer.launch_passive(model,data) as viewer:
        while viewer.is_running():
            start=time.perf_counter();t0=frames[0][0]
            for stamp,qpos in frames:
                if not viewer.is_running():return
                deadline=start+(stamp-t0)/a.speed
                while viewer.is_running() and time.perf_counter()<deadline:
                    time.sleep(min(.01,max(0.,deadline-time.perf_counter())))
                if not viewer.is_running():return
                data.qpos[:]=qpos;mujoco.mj_forward(model,data);viewer.sync()
            if a.once:
                while viewer.is_running():viewer.sync();time.sleep(.05)
                return


if __name__=='__main__':main()
