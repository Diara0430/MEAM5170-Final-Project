"""Causal pre-contact cuboid surface forecasts; offline truth is evaluation only."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

from controllers.box_rotation import from_wxyz
from experiments.analyze_moving_surface import box_signed_distance
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from experiments.shape_catch import simulate
from scene_setup.scene import build_scene


TIPS = ('hand/fingertip', 'hand/fingertip_2', 'hand/fingertip_3', 'hand/thumb_fingertip')


def closest_surface(point, center, rotation, half):
    """最近的长方体表面点：物体内部时选择最近面，外部时允许面、棱或角。"""
    p = rotation.inv().apply(np.asarray(point)-np.asarray(center))
    half = np.asarray(half)
    surface = np.clip(p, -half, half)
    if np.all(np.abs(p) <= half):
        axis = int(np.argmin(half-np.abs(p)))
        surface[axis] = half[axis] if p[axis] >= 0 else -half[axis]
    return np.asarray(center) + rotation.apply(surface)


def robot_tips(model, probe, qpos, arm_q=None):
    # 单独运动学副本：只用当前关节状态和计划关节角；移走物体，避免依赖其真值。
    probe.qpos[:] = qpos
    probe.joint('flight').qpos[:] = [4, 4, 4, 1, 0, 0, 0]
    if arm_q is not None:
        for i, value in enumerate(arm_q, 1):
            probe.joint(f'joint{i}').qpos[0] = value
    mujoco.mj_forward(model, probe)
    return np.array([probe.body(name).xpos.copy() for name in TIPS])


class Audit:
    def __init__(self, model):
        self.model = model
        self.probe = mujoco.MjData(model)
        self.half = model.geom('projectile').size.copy()
        self.truth = {}
        self.forecasts = []
        self.count = Counter()

    def record(self, model, data, info, observer, tracker):
        dt = model.opt.timestep
        step = round(data.time/dt)
        # 真值仅用于事后评分，预测计算不读取该字典。
        self.truth[step] = (data.joint('flight').qpos.copy(), data.qpos.copy(), info['floor'])
        if step % round(.040/dt) or info['first_contact_s'] is not None:
            return
        self.count['sample_times'] += 1
        plan = info.get('applied_reference')
        if observer.estimate is None or observer.rotation_track.reference is None or plan is None:
            self.count['missing_estimate_or_plan'] += 1
            return
        now = float(data.time)
        # 用最新已交付的估计外推；绝不读取未来的 MuJoCo 物体状态。
        center = observer.estimate.at(now)[0]
        rot = observer.rotation_track.at(now)
        tips = robot_tips(model, self.probe, data.qpos)
        points = [closest_surface(tip, center, rot, self.half) for tip in tips]
        digit = int(np.argmin([np.linalg.norm(p-tip) for p, tip in zip(points, tips)]))
        for horizon in (.05, .10):
            future = now+horizon
            if not hasattr(plan, 'intercept_time') or future > plan.intercept_time + 1e-10:
                self.count[f'past_plan_{int(horizon*1000)}ms'] += 1
                continue
            q = np.asarray(plan.reference(future)[0])
            if q.shape != (7,) or not np.all(np.isfinite(q)):
                self.count['invalid_plan'] += 1
                continue
            arm_tip = robot_tips(model, self.probe, data.qpos, q)[digit]
            future_center = observer.estimate.at(future)[0]
            future_rotation = observer.rotation_track.at(future)
            self.forecasts.append(dict(step=step, end_step=step+round(horizon/dt), time_s=now,
                horizon_ms=round(horizon*1000), digit=digit, fixed=points[digit],
                moving=closest_surface(tips[digit], future_center, future_rotation, self.half),
                moving_arm=closest_surface(arm_tip, future_center, future_rotation, self.half),
                arm_tip=arm_tip, current_tip=tips[digit], observed_position_time=observer.frames[-1][0],
                observed_rotation_time=observer.rotation_track.reference_time))

    def finish(self, row):
        results = []
        for f in self.forecasts:
            truth = self.truth.get(f['end_step'])
            # 预测只评价自由飞行；预测终点发生接触或落地的样本不计入。
            if truth is None or truth[2] or (row['first_contact_s'] is not None and
                                 f['end_step']*self.model.opt.timestep >= row['first_contact_s']-1e-9):
                self.count['outside_free_flight'] += 1
                continue
            pose, qpos, _ = truth
            actual_tip = robot_tips(self.model, self.probe, qpos)[f['digit']]
            item = {k: f[k] for k in ('time_s','horizon_ms','digit','observed_position_time','observed_rotation_time')}
            for name in ('fixed','moving','moving_arm'):
                item[name+'_surface_error_mm'] = 1000*abs(box_signed_distance(f[name], pose, self.half))
            item['planned_tip_error_mm'] = 1000*np.linalg.norm(f['arm_tip']-actual_tip)
            actual_gap = max(0., box_signed_distance(actual_tip, pose, self.half))
            static_gap = np.linalg.norm(f['moving']-f['current_tip'])
            planned_gap = np.linalg.norm(f['moving_arm']-f['arm_tip'])
            item['actual_tip_gap_mm'] = 1000*actual_gap
            item['static_gap_error_mm'] = 1000*abs(static_gap-actual_gap)
            item['planned_gap_error_mm'] = 1000*abs(planned_gap-actual_gap)
            results.append(item)
        return results


def save(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(path, rows):
    # 英文图：展示样本中位数及 90th percentile；同一抛掷包含多个相关样本。
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    labels = [f"{r['profile'].title()}\n{r['horizon_ms']} ms" for r in rows]
    x = np.arange(len(rows))
    for ax, keys, title in (
        (axes[0], ('fixed_surface_error_mm', 'moving_surface_error_mm'), 'Surface-point error'),
        (axes[1], ('static_gap_error_mm', 'planned_gap_error_mm'), 'Fingertip gap error')):
        for offset, key, label in zip((-.18, .18), keys, ('Static baseline', 'Motion prediction')):
            med = np.array([r[key+'_median'] for r in rows])
            p90 = np.array([r[key+'_p90'] for r in rows])
            ax.bar(x+offset, med, width=.36, label=label)
            ax.errorbar(x+offset, med, yerr=[np.zeros(len(med)),p90-med], fmt='none', color='black', capsize=3)
        ax.set_xticks(x, labels)
        ax.set_ylabel('Absolute error (mm)')
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Free-flight forecasts: median and 90th percentile')
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds', nargs='+', type=int, required=True)
    p.add_argument('--profiles', nargs='+', choices=('normal','noisy'), default=['normal','noisy'])
    p.add_argument('--cases', type=int, default=8)
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args()
    if args.cases < 1 or args.cases > 8 or len(set(args.seeds)) != len(args.seeds):
        p.error('Use 1-8 cases and unique seeds')
    model = build_scene('box')
    gid = model.geom('projectile').id
    if (model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_BOX or
            not np.allclose(model.geom_size[gid], [.032,.021,.017]) or
            not np.allclose(model.geom_pos[gid], 0) or
            not np.allclose(model.geom_quat[gid], [1,0,0,0])):
        raise ValueError('Forecast requires the documented aligned cuboid geometry')
    center = capture_center(initial(model))
    results, trials = [], []
    for seed in args.seeds:
        for case, position, velocity, *_ in list(throws(center, model.opt.gravity, seed))[:args.cases]:
            for profile in args.profiles:
                audit = Audit(model)
                row = simulate(model, seed, case, position, velocity, profile, 'pose', record_frame=audit.record)
                records = audit.finish(row)
                results.extend(dict(seed=seed,case=case,profile=profile,**r) for r in records)
                trials.append(dict(seed=seed,case=case,profile=profile,held=row['held'],
                    first_contact_s=row['first_contact_s'],scored=len(records),
                    sample_times=audit.count['sample_times'],missing_estimate_or_plan=audit.count['missing_estimate_or_plan'],
                    past_plan_50ms=audit.count['past_plan_50ms'],past_plan_100ms=audit.count['past_plan_100ms'],
                    outside_free_flight=audit.count['outside_free_flight']))
                print(f'{seed} {case} {profile}: {len(records)} scored', flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save(args.output_dir/'forecasts.csv', results)
    save(args.output_dir/'trials.csv', trials)
    summaries = []
    for profile in args.profiles:
        for horizon in (50,100):
            group = [r for r in results if r['profile']==profile and r['horizon_ms']==horizon]
            if not group:
                continue
            summary = dict(profile=profile,horizon_ms=horizon,samples=len(group),
                throws=len({(r['seed'],r['case']) for r in group}))
            for name in ('fixed_surface_error_mm','moving_surface_error_mm','moving_arm_surface_error_mm','planned_tip_error_mm',
                         'static_gap_error_mm','planned_gap_error_mm'):
                values = [r[name] for r in group]
                summary[name+'_median'] = float(np.median(values))
                summary[name+'_p90'] = float(np.percentile(values, 90))
            summary['moving_better_than_fixed'] = sum(r['moving_surface_error_mm'] < r['fixed_surface_error_mm'] for r in group)
            summary['moving_arm_better_than_moving'] = sum(r['moving_arm_surface_error_mm'] < r['moving_surface_error_mm'] for r in group)
            summary['planned_gap_better_than_static'] = sum(r['planned_gap_error_mm'] < r['static_gap_error_mm'] for r in group)
            summaries.append(summary)
    save(args.output_dir/'summary.csv', summaries)
    if summaries:
        plot_summary(args.output_dir/'summary.png', summaries)


if __name__ == '__main__':
    main()
