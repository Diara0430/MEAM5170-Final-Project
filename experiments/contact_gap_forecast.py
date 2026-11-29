"""Shadow audit: post-contact fingertip-to-box gap with causal robot-state forecasts."""
import argparse
from pathlib import Path

import mujoco
import numpy as np

from controllers.box_rotation import from_wxyz
from controllers.contact_pose_reset import contact_reset_prediction
from experiments.analyze_moving_surface import box_signed_distance
from experiments.contact_reset_forecast import Audit as PoseAudit, save
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from experiments.shape_catch import simulate
from experiments.surface_forecast import robot_tips
from scene_setup.scene import build_scene


def point_box_gap(point, center, rotation, half):
    """点到盒体的非负距离；点在内部时为零。"""
    local = rotation.inv().apply(np.asarray(point)-np.asarray(center))
    return float(np.linalg.norm(np.maximum(np.abs(local)-np.asarray(half), 0.)))


def integrate_robot(model, qpos, qvel, horizon):
    """匀速预测所有机器人关节，仅以关节位置界裁剪；无动力学或接触约束。"""
    if horizon < 0:
        raise ValueError('Forecast horizon must be nonnegative')
    result = np.asarray(qpos, dtype=float).copy()
    mujoco.mj_integratePos(model, result, np.asarray(qvel, dtype=float), horizon)
    clipped = 0
    for joint in range(model.njnt):
        if (model.jnt_limited[joint] and model.jnt_type[joint] in
                (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)):
            adr = model.jnt_qposadr[joint]
            before = result[adr]
            result[adr] = np.clip(before, *model.jnt_range[joint])
            clipped += int(abs(result[adr]-before)>1e-12)
    return result, clipped


class GapAudit(PoseAudit):
    def __init__(self, model, seed, case, profile):
        super().__init__(model, seed, case, profile)
        self.robot_truth = {}

    def record(self, model, data, info, observer, tracker):
        dt = model.opt.timestep
        step = round(data.time/dt)
        # 完整未来关节状态只用于仿真结束后的评分，不反馈至预测器。
        self.robot_truth[step] = data.qpos.copy()
        count = len(self.forecasts)
        super().record(model, data, info, observer, tracker)
        if len(self.forecasts) == count:
            return
        now = float(data.time)
        center, rotation, _ = contact_reset_prediction(
            self.position.frames, self.rotation.frames, info['first_contact_s'], now)
        tips = robot_tips(model, self.probe, data.qpos)
        current_gaps = [point_box_gap(tip,center,rotation,self.half) for tip in tips]
        # 基于当前已交付估计选一根指尖，两个方案严格使用同一根。
        digit = int(np.argmin(current_gaps))
        for f in self.forecasts[count:]:
            h = f['horizon_ms']/1000.
            q_future, clipped = integrate_robot(model, data.qpos, data.qvel, h)
            velocity_tip = robot_tips(model, self.probe, q_future)[digit]
            static_tip = tips[digit]
            # 用相同的接触重置物体预测，只改变手指/机械臂运动预测。
            f.update(digit=digit, static_tip=static_tip, velocity_tip=velocity_tip,
                     clipped_joints=clipped,
                     static_gap=point_box_gap(static_tip,f['reset_center'],f['reset_rot'],self.half),
                     velocity_gap=point_box_gap(velocity_tip,f['reset_center'],f['reset_rot'],self.half))

    def finish(self):
        rows = []
        for f in self.forecasts:
            truth = self.truth.get(f['end_step'])
            robot = self.robot_truth.get(f['end_step'])
            if truth is None or robot is None or truth[1]:
                self.count['missing_future_or_floor'] += 1
                continue
            pose = truth[0]
            actual_tip = robot_tips(self.model, self.probe, robot)[f['digit']]
            # 指尖位于盒内时距离取零；这是点到盒体距离，并非碰撞几何间距。
            actual_gap = max(0.,box_signed_distance(actual_tip,pose,self.half))
            item = {k:f[k] for k in ('time_s','since_contact_ms','horizon_ms','digit','pos_time',
                                      'rot_time','reset_ready','post_contact_frames','clipped_joints')}
            item.update(actual_gap_mm=1000*actual_gap,
                static_gap_error_mm=1000*abs(f['static_gap']-actual_gap),
                velocity_gap_error_mm=1000*abs(f['velocity_gap']-actual_gap),
                static_tip_error_mm=1000*np.linalg.norm(f['static_tip']-actual_tip),
                velocity_tip_error_mm=1000*np.linalg.norm(f['velocity_tip']-actual_tip),
                object_center_error_mm=1000*np.linalg.norm(f['reset_center']-pose[:3]),
                object_angle_error_deg=np.rad2deg((from_wxyz(pose[3:]).inv()*f['reset_rot']).magnitude()))
            rows.append(item)
        return rows


def summarize(rows, profiles):
    output=[]
    for profile in profiles:
        for horizon in (20,50):
            for phase,lo,hi in (('early',0,80),('late',80,240)):
                group=[r for r in rows if r['profile']==profile and r['horizon_ms']==horizon and lo<=r['since_contact_ms']<hi]
                if not group:continue
                item=dict(profile=profile,horizon_ms=horizon,phase=phase,samples=len(group),
                          throws=len({(r['seed'],r['case']) for r in group}),
                          reset_ready_samples=sum(r['reset_ready'] for r in group),
                          clipped_samples=sum(r['clipped_joints']>0 for r in group))
                for key in ('static_gap_error_mm','velocity_gap_error_mm','static_tip_error_mm',
                            'velocity_tip_error_mm','object_center_error_mm'):
                    vals=[r[key] for r in group]
                    item[key+'_median']=float(np.median(vals));item[key+'_p90']=float(np.percentile(vals,90))
                item['velocity_gap_better_samples']=sum(r['velocity_gap_error_mm']<r['static_gap_error_mm'] for r in group)
                item['velocity_tip_better_samples']=sum(r['velocity_tip_error_mm']<r['static_tip_error_mm'] for r in group)
                output.append(item)
    return output


def plot(path, rows):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    labels=[f"{r['profile'].title()} {r['horizon_ms']} ms\n{r['phase'].title()}" for r in rows]
    x=np.arange(len(rows))
    for ax,metric,title in zip(axes,('gap_error_mm','tip_error_mm'),('Fingertip-to-box gap','Fingertip position')):
        for shift,mode,label in ((-.18,'static','Frozen robot'),(.18,'velocity','Constant joint velocity')):
            med=np.array([r[mode+'_'+metric+'_median'] for r in rows]);p90=np.array([r[mode+'_'+metric+'_p90'] for r in rows])
            ax.bar(x+shift,med,width=.36,label=label)
            ax.errorbar(x+shift,med,yerr=[np.zeros(len(med)),p90-med],fmt='none',color='black',capsize=2)
        ax.set_xticks(x,labels,rotation=45,ha='right',fontsize=8);ax.set_ylabel('Absolute error (mm)')
        ax.set_title(title);ax.grid(axis='y',alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Post-contact gap forecast: median and 90th percentile')
    fig.savefig(path,dpi=160);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,required=True);p.add_argument('--cases',type=int,default=8)
    p.add_argument('--profiles',nargs='+',choices=('normal','noisy'),default=['normal','noisy'])
    p.add_argument('--output-dir',required=True,type=Path);a=p.parse_args()
    if not 1<=a.cases<=8 or len(set(a.seeds))!=len(a.seeds) or len(set(a.profiles))!=len(a.profiles):
        p.error('Use 1-8 cases and unique seeds and profiles')
    m=build_scene('box');gid=m.geom('projectile').id
    if (m.geom_type[gid]!=mujoco.mjtGeom.mjGEOM_BOX or not np.allclose(m.geom_size[gid],[.032,.021,.017])
            or not np.allclose(m.geom_pos[gid],0) or not np.allclose(m.geom_quat[gid],[1,0,0,0])):
        raise ValueError('Requires the documented aligned cuboid geometry')
    center=capture_center(initial(m));rows=[];trials=[]
    for seed in a.seeds:
        for case,pos,vel,*_ in list(throws(center,m.opt.gravity,seed))[:a.cases]:
            for profile in a.profiles:
                audit=GapAudit(m,seed,case,profile)
                result=simulate(m,seed,case,pos,vel,profile,'pose',record_frame=audit.record)
                scored=audit.finish();rows.extend(dict(seed=seed,case=case,profile=profile,**r) for r in scored)
                trials.append(dict(seed=seed,case=case,profile=profile,accepted=result['accepted'],held=result['held'],
                    qualified=result['qualified'],first_contact_s=result['first_contact_s'],
                    peak_normal_first100ms_N=result['peak_normal_first100ms_N'],joint_margin_rad=result['joint_margin_rad'],
                    peak_accel=result['peak_accel'],eligible_ticks=audit.count['eligible_ticks'],
                    missing_observations=audit.count['missing_observations'],missing_future_or_floor=audit.count['missing_future_or_floor'],
                    snapshots=len(scored)))
                print(seed,case,profile,'held',result['held'],'scored',len(scored),flush=True)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    save(a.output_dir/'forecasts.csv',rows);save(a.output_dir/'trials.csv',trials)
    summary=summarize(rows,a.profiles);save(a.output_dir/'summary.csv',summary)
    if summary:plot(a.output_dir/'summary.png',summary)


if __name__=='__main__':main()
