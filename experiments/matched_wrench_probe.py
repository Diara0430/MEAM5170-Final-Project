"""Capture contact geometry then solve an offline gravity-wrench diagnostic.

No additional optimization runs during the simulated controller loop. The QP/LP
model is simplified and cannot certify dynamic catching or actuator feasibility.
"""
import argparse
from pathlib import Path
from unittest.mock import patch
import mujoco
import numpy as np
from experiments import matched_contact_audit,phase_loss_audit
from experiments.contact_tangential_audit import ContactMotionAudit
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center,throws
from experiments.proximal_cushion_study import save
from experiments.static_wrench_diagnostic import gravity_wrench
from scene_setup.scene import build_scene


POLICIES=('original','shadow','active','original_repeat')


class WrenchProbe(ContactMotionAudit):
    def __init__(self,model):
        super().__init__(model);self.snapshots=[]

    def observe(self,model,data,t,onset,close,previous_velocity,reference):
        super().observe(model,data,t,onset,close,previous_velocity,reference)
        dt=model.opt.timestep;step=round((t-onset)/dt)
        if step<0 or step%10!=0:return  # 20 ms for the present 2 ms simulation
        obj=data.body('projectile');center=obj.xipos.copy();items=[]
        measured=np.empty(6)
        for i,contact in enumerate(data.contact):
            if self.mapping.projectile not in (contact.geom1,contact.geom2) or contact.efc_address<0:continue
            other=contact.geom1 if contact.geom2==self.mapping.projectile else contact.geom2
            group=self.mapping.group.get(other)
            if group is None:continue
            mujoco.mj_contactForce(model,data,i,measured)
            if measured[0]<.02:continue
            # 接触基向量统一为作用于物体的方向，与现有 friction_hold 的约定一致。
            sign=1. if contact.geom2==self.mapping.projectile else -1.
            basis=sign*contact.frame.reshape(3,3).T.copy()
            items.append(dict(offset=contact.pos.copy()-center,basis=basis,
                              mu=contact.friction[:2].copy(),group=int(group),normal_N=float(measured[0])))
        velocity=data.joint('flight').qvel.copy()
        self.snapshots.append(dict(ms=round(1000.*(t-onset),6),contacts=items,linear_velocity=velocity[:3].copy(),
            linear_speed_m_s=float(np.linalg.norm(velocity[:3])),angular_speed_rad_s=float(np.linalg.norm(velocity[3:]))))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--case',type=int,choices=range(8),required=True);p.add_argument('--profile',choices=('normal','noisy'),required=True)
    p.add_argument('--captures',type=int,default=2);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    if not 1<=a.captures<=10:p.error('captures must be 1-10')
    a.output_dir.mkdir(parents=True,exist_ok=True);m=build_scene('box');center=capture_center(initial(m))
    case,pos,vel,*_=next(x for x in throws(center,m.opt.gravity,a.seed) if x[0]==a.case)
    mass=float(m.body_mass[m.body('projectile').id]);radius=float(np.linalg.norm(m.geom('projectile').size))
    captures=[];trials=[];states=[];contacts=[];diagnostics=[]
    for attempt in range(a.captures):
        base,capture,_=matched_contact_audit.run_one(m,a.seed,case,pos,vel,a.profile,1.)
        eligible=bool(base['accepted'] and capture['first_contact'] is not None)
        captures.append(dict(seed=a.seed,case=a.case,profile=a.profile,capture=attempt+1,
            eligible=int(eligible),accepted=base['accepted'],first_contact_s=base['first_contact_s'],held=base['held']))
        save(a.output_dir/'captures.csv',captures)
        if not eligible:print('capture',attempt+1,'ineligible',flush=True);continue
        shift=(a.seed+a.case+attempt)%len(POLICIES)
        for policy in POLICIES[shift:]+POLICIES[:shift]:
            holders=[]
            def factory(model):
                probe=WrenchProbe(model);holders.append(probe);return probe
            with patch.object(phase_loss_audit,'ContactMotionAudit',factory):
                row,_,_,_=phase_loss_audit.run_branch(m,a.seed,case,pos,vel,a.profile,policy,capture)
            if row['first_state_max_abs_diff'] is None or row['first_state_max_abs_diff']>1e-9 or row['first_contact_s']!=base['first_contact_s'] or not row['accepted']:
                raise AssertionError('First-contact mismatch')
            if len(holders)!=1:raise AssertionError('Unexpected contact probe count')
            trial=dict(seed=a.seed,case=a.case,profile=a.profile,capture=attempt+1,policy=policy,
                held=row['held'],qualified=row['qualified'],floor_s=row['floor_s'],first_contact_s=row['first_contact_s'],
                first_state_max_abs_diff=row['first_state_max_abs_diff'],deadline_misses=row['deadline_misses'],
                probe_frames=len(holders[0].snapshots))
            trials.append(trial)
            # 所有优化均在本分支仿真结束后离线进行，不影响该分支控制时序。
            previous_snapshot=None
            for snap in holders[0].snapshots:
                ident=dict(seed=a.seed,case=a.case,profile=a.profile,capture=attempt+1,policy=policy,ms=snap['ms'])
                interval_accel=None
                if previous_snapshot is not None:
                    interval=(snap['ms']-previous_snapshot['ms'])/1000.
                    if interval<=0:raise AssertionError('Non-increasing snapshot time')
                    interval_accel=float(np.linalg.norm(snap['linear_velocity']-previous_snapshot['linear_velocity'])/interval)
                states.append(dict(**ident,contact_count=len(snap['contacts']),mass_kg=mass,radius_m=radius,
                    gravity_x=m.opt.gravity[0],gravity_y=m.opt.gravity[1],gravity_z=m.opt.gravity[2],
                    linear_speed_m_s=snap['linear_speed_m_s'],angular_speed_rad_s=snap['angular_speed_rad_s'],
                    interval_accel_m_s2=interval_accel))
                for index,c in enumerate(snap['contacts']):
                    b=c['basis'];r=c['offset']
                    contacts.append(dict(**ident,contact=index,group=c['group'],normal_N=c['normal_N'],
                        rx=r[0],ry=r[1],rz=r[2],nx=b[0,0],ny=b[1,0],nz=b[2,0],
                        t1x=b[0,1],t1y=b[1,1],t1z=b[2,1],t2x=b[0,2],t2y=b[1,2],t2z=b[2,2],
                        mu1=c['mu'][0],mu2=c['mu'][1]))
                for cap in (12.,100.):
                    for mu_scale in (.5,1.):
                        outcome=gravity_wrench(snap['contacts'],mass,m.opt.gravity,radius,cap,mu_scale)
                        diagnostics.append(dict(**ident,contact_count=len(snap['contacts']),normal_cap_N=cap,
                            friction_scale=mu_scale,linear_speed_m_s=snap['linear_speed_m_s'],
                            angular_speed_rad_s=snap['angular_speed_rad_s'],interval_accel_m_s2=interval_accel,**outcome))
                previous_snapshot=snap
            print('capture',attempt+1,policy,'held',row['held'],'floor',row['floor_s'],
                  'frames',len(holders[0].snapshots),flush=True)
        for filename,rows in [('trials.csv',trials),('states.csv',states),('contacts.csv',contacts),('wrench.csv',diagnostics)]:
            if rows:save(a.output_dir/filename,rows)
    print('captures',len(captures),'eligible',sum(x['eligible'] for x in captures),'trials',len(trials),flush=True)


if __name__=='__main__':main()
