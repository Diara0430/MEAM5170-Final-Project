"""Visualize one 3D cuboid catch from memory without saving a video."""
import argparse
import time
from pathlib import Path
import mujoco
from experiments.drop_monitor import DropMonitor
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from experiments.shape_catch import simulate
from scene_setup.scene import build_scene


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=1701)
    p.add_argument('--case', type=int, choices=range(8), default=0)
    p.add_argument('--profile', choices=('normal','noisy'), default='normal')
    p.add_argument('--speed', type=float, default=.25, help='Playback speed: .25 is quarter speed')
    p.add_argument('--once', action='store_true', help='Stop on the last frame instead of looping')
    p.add_argument('--headless', action='store_true', help='Run a simulation check without a window')
    p.add_argument('--output-dir', type=Path, help='Optionally save monitoring CSV and an English plot')
    args = p.parse_args()
    if not 0 < args.speed <= 4: p.error('--speed must be in (0, 4]')

    # 创建三维长方体场景，并生成与指定随机种子对应的飞行轨迹。
    model = build_scene('box'); center = capture_center(initial(model))
    case, position, velocity, *_ = next(row for row in throws(center, model.opt.gravity, args.seed)
                                       if row[0] == args.case)
    frames = []; stride = max(1, round(.010 / model.opt.timestep)); monitor=DropMonitor(model.opt.timestep)
    def record(model, data, info, observer, tracker):
        palm=data.body('hand/palm_lower'); obj=data.body('projectile')
        monitor.record(data.time,info['first_contact_s'],info['floor'],info['finger_contact'],info['drift_mm'],
                       palm.xpos,palm.xmat.reshape(3,3),obj.xpos,obj.xmat.reshape(3,3))
        # 只在内存中保存每 10 ms 的位置，用于稍后的慢动作回放。
        if round(data.time / model.opt.timestep) % stride == 0:
            frames.append((float(data.time), data.qpos.copy(),monitor.samples[-1].copy()))
    print('Running the full catch simulation. The viewer opens after it finishes...', flush=True)
    result = simulate(model, args.seed, case, position, velocity, args.profile, 'pose', record_frame=record)
    print(f"Result: accepted={result.get('accepted')}, contact_s={result.get('first_contact_s')}, "
          f"held={result.get('held')}, qualified={result.get('qualified')}, frames={len(frames)}", flush=True)
    summary=monitor.summary()
    print(f"Monitor: floor_after_contact={summary['floor_after_contact']}, "
          f"floor_before_contact={summary['floor_before_contact']}, "
          f"first_floor_s={summary['first_floor_s']}, "
          f"observed_after_contact_s={summary['observed_after_contact_s']}, "
          f"max_drift_mm={summary['max_drift_mm']}, "
          f"longest_finger_gap_ms={summary['longest_finger_gap_ms']}, "
          f"first_drift_over_25mm_s={summary['first_drift_over_limit_s']}, "
          f"max_relative_rotation_deg={summary['max_relative_rotation_deg']}, "
          f"complete={summary['observation_complete']}",flush=True)
    if args.output_dir:
        monitor.save(args.output_dir)
        print(f'Monitoring CSV and plot: {args.output_dir.resolve()}',flush=True)
    if not frames: raise RuntimeError('No replay frames were recorded')
    if args.headless: return

    # 回放已计算的仿真状态；关闭窗口即可退出，不会写视频文件。
    try:
        from mujoco import viewer as mjviewer
    except ImportError as exc:
        raise SystemExit(f'Cannot load MuJoCo viewer: {exc}') from exc
    data = mujoco.MjData(model)
    print('Playing the catch. Close the MuJoCo window to exit; no file is saved.', flush=True)
    with mjviewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            start = time.perf_counter(); t0 = frames[0][0]
            for stamp, qpos, observation in frames:
                if not viewer.is_running(): return
                deadline = start + (stamp-t0) / args.speed
                while viewer.is_running() and time.perf_counter() < deadline:
                    time.sleep(min(.01, max(0., deadline-time.perf_counter())))
                if not viewer.is_running(): return
                data.qpos[:] = qpos
                mujoco.mj_forward(model, data)
                # 英文叠字与记录帧同步；短暂无手指接触不是“已掉落”。
                drift=observation['drift_mm'];angle=observation['rotation_deg']
                viewer.set_texts((None,None,'Time (s)\nFloor contact\nFinger contact\nHold drift (mm)\nHold rotation (deg)',
                    f"{stamp:.2f}\n{observation['floor']}\n{observation['finger_contact']}\n"
                    f"{drift:.1f}\n{angle:.1f}" if drift is not None and angle is not None else
                    f"{stamp:.2f}\n{observation['floor']}\n{observation['finger_contact']}\n--\n--"))
                viewer.sync()
            if args.once:
                print('Playback finished. Close the window to exit.', flush=True)
                while viewer.is_running(): viewer.sync(); time.sleep(.05)
                return


if __name__ == '__main__': main()
