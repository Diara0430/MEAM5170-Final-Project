"""Paired cuboid trials: smaller proximal goals and force-driven arm cushioning."""
import argparse
import csv
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from controllers.contact_admittance import ContactAdmittance
from controllers.proximal_cushion import ProximalCushionClosure
from experiments import contact_preview, rolling_reach
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from experiments.shape_catch import simulate
from scene_setup.scene import build_scene


VARIANTS=('original','shorter','cushion','combined')


class MotionAudit:
    def __init__(self,model):
        self.flight=model.joint('flight').dofadr[0]
        self.palm=model.body('hand/palm_lower').id
        self.qadr=[model.joint(f'hand/{i}').qposadr[0] for i in (1,5,9)]
        self.dofs=[model.joint(f'hand/{i}').dofadr[0] for i in (1,5,9)]
        self.previous_velocity=None;self.axis=None;self.origin=None;self.rows=[]

    def record(self,model,data,info,observer,tracker):
        onset=info['first_contact_s'];t=float(data.time)
        if onset is None:
            self.previous_velocity=data.qvel[self.flight:self.flight+3].copy()
            return
        ms=1000*(t-onset)
        if ms>200.00001:return
        if self.axis is None:
            velocity=self.previous_velocity
            if velocity is None or np.linalg.norm(velocity)<1e-8:return
            self.axis=velocity/np.linalg.norm(velocity)
            self.origin=data.body(self.palm).xpos.copy()
        jac=np.empty((3,model.nv));mujoco.mj_jac(model,data,jac,None,data.body(self.palm).xpos,self.palm)
        relative=data.qvel[self.flight:self.flight+3]-jac@data.qvel
        self.rows.append(dict(ms=ms,outward_m_s=max(0.,-float(relative@self.axis)),
            palm_retreat_mm=1000*float((data.body(self.palm).xpos-self.origin)@self.axis),
            proximal_max_rad=float(np.max(data.qpos[self.qadr])),
            proximal_peak_speed_rad_s=float(np.max(np.abs(data.qvel[self.dofs])))))

    def summary(self):
        def peak(field,lo=0.,hi=200.01):
            values=[r[field] for r in self.rows if lo<=r['ms']<hi]
            return max(values) if values else None
        return dict(rebound_0_80_m_s=peak('outward_m_s',0,80),
            rebound_80_200_m_s=peak('outward_m_s',80,200.01),
            palm_retreat_200_mm=peak('palm_retreat_mm'),proximal_peak_rad=peak('proximal_max_rad'),
            proximal_peak_speed_rad_s=peak('proximal_peak_speed_rad_s'),motion_frames=len(self.rows))


def run_one(model,seed,case,pos,vel,profile,variant,*,record_frame=None):
    audit=MotionAudit(model);buffer=[]
    original_trial=rolling_reach.trial;original_run=contact_preview.run_case

    def select_trial(*args,**kwargs):
        if variant in ('shorter','combined'):
            kwargs['hand_controller_factory']=ProximalCushionClosure
        return original_trial(*args,**kwargs)

    def select_run(*args,**kwargs):
        if variant in ('cushion','combined'):
            def factory(m,d,t,v):
                controller=ContactAdmittance(m,d,t,v);buffer.append(controller);return controller
            # 原本的平滑制动参考由接触后导纳参考替换；不会叠加两套参考。
            kwargs['follow_through']=None;kwargs['buffer_factory']=factory
        return original_run(*args,**kwargs)

    def record(m,d,info,observer,tracker):
        audit.record(m,d,info,observer,tracker)
        if record_frame is not None:record_frame(m,d,info,observer,tracker)

    with patch.object(rolling_reach,'trial',select_trial),patch.object(contact_preview,'run_case',select_run):
        result=simulate(model,seed,case,pos,vel,profile,'pose',record_frame=record)
    control=buffer[0].rows if buffer else []
    result.update(variant=variant,**audit.summary(),buffer_started=int(bool(buffer)),
        buffer_qp_failed=sum(r['qp_failed'] for r in control),
        buffer_steps=len(control),buffer_over_2ms=sum(r['wall_ms']>2. for r in control),
        buffer_reference_limit_steps=sum(r['reference_speed']>1.00001 or r['reference_accel']>4.00001 or r['reference_margin']< -1e-6 for r in control))
    return result


def save(path,rows):
    if rows:
        cols=list(dict.fromkeys(k for row in rows for k in row))
        with path.open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader();writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,required=True);p.add_argument('--cases',type=int,default=8)
    p.add_argument('--profiles',nargs='+',choices=('normal','noisy'),default=['normal','noisy'])
    p.add_argument('--variants',nargs='+',choices=VARIANTS,default=list(VARIANTS))
    p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    if not 1<=a.cases<=8 or len(set(a.seeds))!=len(a.seeds) or len(set(a.variants))!=len(a.variants):
        p.error('Use unique seeds/variants and 1-8 cases')
    m=build_scene('box');center=capture_center(initial(m));rows=[]
    a.output_dir.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        for case,pos,vel,*_ in list(throws(center,m.opt.gravity,seed))[:a.cases]:
            for profile in a.profiles:
                shift=(seed+case)%len(a.variants)
                for variant in a.variants[shift:]+a.variants[:shift]:
                    row=run_one(m,seed,case,pos,vel,profile,variant);rows.append(row)
                    print(seed,case,profile,variant,'held',row['held'],'qual',row['qualified'],
                          'rebound',row['rebound_80_200_m_s'],'retreat',row['palm_retreat_200_mm'],flush=True)
                save(a.output_dir/'trials.csv',rows)


if __name__=='__main__':main()
