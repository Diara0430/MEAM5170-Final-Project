"""Paired shadow audit of contact-reset versus unreset object forecasts."""
import argparse
import csv
from collections import Counter, deque
from pathlib import Path

import mujoco
import numpy as np

from controllers.box_rotation import RotationTrack, from_wxyz
from controllers.contact_pose_reset import contact_reset_prediction
from experiments.analyze_moving_surface import box_signed_distance
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from experiments.shape_catch import simulate
from experiments.surface_forecast import closest_surface, robot_tips
from scene_setup.scene import build_scene


class DelayedPosition:
    """只从已交付的最近 4 帧拟合短期匀速，不使用接触之后的真实速度。"""
    def __init__(self, rng, latency, noise):
        self.rng, self.latency, self.noise = rng, latency, noise
        self.pending = deque()
        self.frames = deque(maxlen=4)
        self.last = -np.inf

    def sample(self, t, truth):
        if t <= self.last:
            raise ValueError('Measurement timestamps must increase')
        self.last = t
        self.pending.append((t, np.asarray(truth).copy()+self.rng.normal(0, self.noise, 3)))
        while self.pending and self.pending[0][0]+self.latency <= t+1e-9:
            self.frames.append(self.pending.popleft())

    def predict(self, t):
        if len(self.frames) < 4:
            return None
        times = np.array([stamp for stamp, _ in self.frames])
        positions = np.array([point for _, point in self.frames])
        centered = times-times.mean()
        velocity = centered @ positions / (centered @ centered)
        return positions.mean(axis=0)+(t-times.mean())*velocity


class Audit:
    def __init__(self, model, seed, case, profile):
        noisy = profile == 'noisy'
        latency, noise = (.040, .004) if noisy else (.020, .002)
        self.position = DelayedPosition(np.random.default_rng(np.random.SeedSequence([seed,case,13001])),latency,noise)
        self.rotation = RotationTrack(np.random.default_rng(np.random.SeedSequence([seed,case,13002])),latency,2. if noisy else 1.)
        self.model = model
        self.probe = mujoco.MjData(model)
        self.half = model.geom('projectile').size.copy()
        self.truth, self.forecasts, self.count = {}, [], Counter()

    def record(self, model, data, info, observer, tracker):
        dt = model.opt.timestep
        step, now = round(data.time/dt), float(data.time)
        # 全部真值仅保存以供未来离线评分。相机测量加入噪声并经过排队延迟。
        pose = data.joint('flight').qpos.copy()
        self.truth[step] = (pose, bool(info['floor']))
        if step % round(.020/dt):
            return
        self.position.sample(now, pose[:3])
        self.rotation.sample(now, pose[3:])
        onset = info['first_contact_s']
        if onset is None or now-onset > .240+1e-9 or info['floor']:
            return
        self.count['eligible_ticks'] += 1
        if self.position.predict(now) is None or self.rotation.reference is None:
            self.count['missing_observations'] += 1
            return
        # 当前机器人关节状态是测量值；新相机只作为旁路记录，不改变控制器。
        tips = robot_tips(model, self.probe, data.qpos)
        center = self.position.predict(now)
        rot = self.rotation.at(now)
        points = [closest_surface(tip, center, rot, self.half) for tip in tips]
        digit = int(np.argmin([np.linalg.norm(point-tip) for point,tip in zip(points,tips)]))
        for horizon in (.020,.050):
            future = now+horizon
            if future-onset > .240+1e-9:
                self.count['past_window'] += 1
                continue
            static_center = self.position.frames[-1][1].copy()
            static_rot = self.rotation.frames[-1][1]
            moving_center = self.position.predict(future)
            moving_rot = self.rotation.at(future)
            # 触碰发生后，拟合时丢弃接触之前采到的速度历史；数据不足时保持最近观测。
            reset_center, reset_rot, reset_ready = contact_reset_prediction(
                self.position.frames, self.rotation.frames, onset, future)
            self.forecasts.append(dict(end_step=step+round(horizon/dt),time_s=now,
                since_contact_ms=1000*(now-onset),horizon_ms=round(1000*horizon),digit=digit,
                pos_time=self.position.frames[-1][0],rot_time=self.rotation.frames[-1][0],
                reset_ready=int(reset_ready),post_contact_frames=sum(t > onset+1e-9 for t,_ in self.position.frames),
                static_center=static_center,moving_center=moving_center,
                static_rot=static_rot,moving_rot=moving_rot,reset_center=reset_center,reset_rot=reset_rot,
                static_surface=closest_surface(tips[digit],static_center,static_rot,self.half),
                moving_surface=closest_surface(tips[digit],moving_center,moving_rot,self.half),
                reset_surface=closest_surface(tips[digit],reset_center,reset_rot,self.half)))

    def finish(self):
        rows = []
        for f in self.forecasts:
            truth = self.truth.get(f['end_step'])
            if truth is None or truth[1]:
                self.count['missing_future_or_floor'] += 1
                continue
            pose = truth[0]
            rot = from_wxyz(pose[3:])
            row = {k:f[k] for k in ('time_s','since_contact_ms','horizon_ms','digit','pos_time','rot_time','reset_ready','post_contact_frames')}
            for mode in ('static','moving','reset'):
                row[mode+'_center_error_mm'] = 1000*np.linalg.norm(f[mode+'_center']-pose[:3])
                row[mode+'_angle_error_deg'] = np.rad2deg((rot.inv()*f[mode+'_rot']).magnitude())
                row[mode+'_surface_error_mm'] = 1000*abs(box_signed_distance(f[mode+'_surface'],pose,self.half))
            rows.append(row)
        return rows


def save(path, rows):
    if rows:
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def summarize(rows, profiles):
    output = []
    for profile in profiles:
        for horizon in (20,50):
            for phase, low, high in (('early',0,80),('late',80,240)):
                group=[r for r in rows if r['profile']==profile and r['horizon_ms']==horizon and low<=r['since_contact_ms']<high]
                if not group:
                    continue
                summary=dict(profile=profile,horizon_ms=horizon,phase=phase,snapshots=len(group),
                             throws=len({(r['seed'],r['case']) for r in group}))
                for measure in ('center_error_mm','angle_error_deg','surface_error_mm'):
                    for mode in ('static','moving','reset'):
                        vals=[r[mode+'_'+measure] for r in group]
                        summary[mode+'_'+measure+'_median']=float(np.median(vals))
                        summary[mode+'_'+measure+'_p90']=float(np.percentile(vals,90))
                    summary['moving_better_'+measure]=sum(r['moving_'+measure]<r['static_'+measure] for r in group)
                    summary['reset_better_moving_'+measure]=sum(r['reset_'+measure]<r['moving_'+measure] for r in group)
                summary['reset_ready_samples']=sum(r['reset_ready'] for r in group)
                output.append(summary)
    return output


def plot(path, rows):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    labels=[f"{r['profile'].title()} {r['horizon_ms']} ms\n{r['phase'].title()}" for r in rows]
    x=np.arange(len(rows))
    for ax,metric,title in zip(axes,('center_error_mm','surface_error_mm'),('Center position','Predicted surface point')):
        for offset,mode,label in ((-.25,'static','Latest measurement'),(0.,'moving','Unreset velocity'),(.25,'reset','Contact reset')):
            med=np.array([r[mode+'_'+metric+'_median'] for r in rows])
            p90=np.array([r[mode+'_'+metric+'_p90'] for r in rows])
            ax.bar(x+offset,med,width=.25,label=label)
            ax.errorbar(x+offset,med,yerr=[np.zeros(len(med)),p90-med],fmt='none',color='black',capsize=2)
        ax.set_xticks(x,labels,rotation=45,ha='right',fontsize=8)
        ax.set_ylabel('Absolute error (mm)');ax.set_title(title);ax.grid(axis='y',alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle('Contact-reset forecast: median and 90th percentile')
    fig.savefig(path,dpi=160);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,required=True)
    p.add_argument('--cases',type=int,default=8)
    p.add_argument('--profiles',nargs='+',choices=('normal','noisy'),default=['normal','noisy'])
    p.add_argument('--output-dir',required=True,type=Path)
    a=p.parse_args()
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
                audit=Audit(m,seed,case,profile)
                result=simulate(m,seed,case,pos,vel,profile,'pose',record_frame=audit.record)
                scored=audit.finish()
                rows.extend(dict(seed=seed,case=case,profile=profile,**r) for r in scored)
                trials.append(dict(seed=seed,case=case,profile=profile,accepted=result['accepted'],held=result['held'],
                    qualified=result['qualified'],first_contact_s=result['first_contact_s'],
                    peak_normal_first100ms_N=result['peak_normal_first100ms_N'],
                    joint_margin_rad=result['joint_margin_rad'],peak_accel=result['peak_accel'],
                    eligible_ticks=audit.count['eligible_ticks'],missing_observations=audit.count['missing_observations'],
                    missing_future_or_floor=audit.count['missing_future_or_floor'],snapshots=len(scored)))
                print(seed,case,profile,'held',result['held'],'scored',len(scored),flush=True)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    save(a.output_dir/'forecasts.csv',rows);save(a.output_dir/'trials.csv',trials)
    summaries=summarize(rows,a.profiles);save(a.output_dir/'summary.csv',summaries)
    if summaries:plot(a.output_dir/'summary.png',summaries)


if __name__=='__main__':main()
