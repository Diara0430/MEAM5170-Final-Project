"""Re-run one contact-gap trial and view it from memory; no replay file is saved."""
import argparse
import time

import mujoco
import mujoco.viewer

from experiments.contact_gap_forecast import GapAudit
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from experiments.shape_catch import simulate
from scene_setup.scene import build_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=1371)
    parser.add_argument('--case', type=int, choices=range(8), default=0)
    parser.add_argument('--profile', choices=('normal','noisy'), default='normal')
    parser.add_argument('--speed', type=float, default=.25, help='Playback speed; .25 is quarter speed')
    parser.add_argument('--once', action='store_true', help='Stop at the last frame instead of looping')
    parser.add_argument('--headless', action='store_true', help='Check the simulation without opening a window')
    args = parser.parse_args()
    if not 0 < args.speed <= 4:
        parser.error('--speed must be in (0, 4]')

    model = build_scene('box')
    center = capture_center(initial(model))
    case, position, velocity, *_ = next(row for row in throws(center,model.opt.gravity,args.seed) if row[0]==args.case)
    audit = GapAudit(model,args.seed,case,args.profile)
    frames = []
    stride = max(1,round(.010/model.opt.timestep))

    def record(model, data, info, observer, tracker):
        # 保留原实验的旁路评估；只把回放帧放在内存，不写入视频或数据文件。
        audit.record(model,data,info,observer,tracker)
        if round(data.time/model.opt.timestep) % stride == 0:
            frames.append((float(data.time),data.qpos.copy()))

    print('Running simulation; the viewer opens after the run finishes...',flush=True)
    result=simulate(model,args.seed,case,position,velocity,args.profile,'pose',record_frame=record)
    scored=audit.finish()
    print(f"Run finished: seed={args.seed}, case={case}, profile={args.profile}, "
          f"held={result['held']}, qualified={result['qualified']}, "
          f"scored forecasts={len(scored)}, frames={len(frames)}",flush=True)
    if not frames:raise RuntimeError('Simulation produced no playback frames')
    if args.headless:return

    data=mujoco.MjData(model)
    print('Close the viewer window to exit. No video file is saved.',flush=True)
    with mujoco.viewer.launch_passive(model,data) as viewer:
        while viewer.is_running():
            start=time.perf_counter();t0=frames[0][0]
            for stamp,qpos in frames:
                if not viewer.is_running():return
                deadline=start+(stamp-t0)/args.speed
                while viewer.is_running() and time.perf_counter()<deadline:
                    time.sleep(min(.01,max(0.,deadline-time.perf_counter())))
                if not viewer.is_running():return
                data.qpos[:]=qpos
                mujoco.mj_forward(model,data)
                viewer.sync()
            if args.once:
                while viewer.is_running():viewer.sync();time.sleep(.05)
                return


if __name__=='__main__':main()
