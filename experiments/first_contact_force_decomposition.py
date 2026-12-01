"""Diagnose MuJoCo generalized-force contributions at first hand contact.

The decomposition solves M a = qfrc_smooth + qfrc_constraint using the actual
solved state. It is an algebraic accounting at a shared state, not an ablation
or a claim that removing one force would leave all others unchanged.
"""
import argparse
import csv
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
from controllers import timing
from experiments import contact_preview, hold_contact_dense_trace
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from scene_setup.scene import build_scene


def save(path, rows):
    if rows:
        with path.open('w', newline='', encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


def contact_terms(model,data):
    projectile=model.geom('projectile').id
    selected=[]; contacts=[]
    for i,c in enumerate(data.contact):
        if projectile not in (c.geom1,c.geom2):continue
        other=c.geom2 if c.geom1==projectile else c.geom1
        body=int(model.geom_bodyid[other]);name=model.body(body).name or ''
        if not name.startswith('hand/'):continue
        if c.efc_address<0:continue
        selected.append(i)
        wrench=np.zeros(6);mujoco.mj_contactForce(model,data,i,wrench)
        contacts.append(dict(contact_index=i,hand_body=name,hand_geom=model.geom(other).name or str(other),
                             normal_N=float(wrench[0]),tangent1_N=float(wrench[1]),
                             tangent2_N=float(wrench[2]),distance_m=float(c.dist)))
    types=np.asarray(data.efc_type[:data.nefc]);ids=np.asarray(data.efc_id[:data.nefc])
    mask=np.isin(types,[int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS),
                        int(mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL),
                        int(mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC)]) & np.isin(ids,selected)
    force=np.zeros(data.nefc);force[mask]=data.efc_force[:data.nefc][mask]
    generalized=np.zeros(model.nv)
    if data.nefc:mujoco.mj_mulJacTVec(model,data,generalized,force)
    return generalized,contacts,int(mask.sum())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--case',type=int,required=True)
    p.add_argument('--shape',choices=('box','rock'),required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    timing.set_mode('fixed');model=build_scene(args.shape)
    center=capture_center(initial(model))
    case,pos,vel,*_=next(x for x in throws(center,model.opt.gravity,args.seed) if x[0]==args.case)
    hold_contact_dense_trace.TRACE_ROOT=args.output_dir
    dofs=[int(model.joint(f'joint{i}').dofadr[0]) for i in range(1,8)]
    rows=[];contacts=[];diagnostics=[]
    for policy in ('shadow','active','shadow_repeat'):
        real=contact_preview.run_case; captured=[]; previous_frame=mujoco.MjData(model)
        def wrapper(*a,**kw):
            original=kw['step_observer']
            original_frame=kw['frame_observer']
            def frame(m,d,info):
                mujoco.mj_copyData(previous_frame,m,d)
                return original_frame(m,d,info)
            kw['frame_observer']=frame
            def step(m,d,t,onset,close,previous,reference):
                if not captured and abs(t-onset)<1e-9:
                    mass=np.empty((m.nv,m.nv));mujoco.mj_fullM(m,d,mass)
                    obj_force,found,nrows=contact_terms(m,d)
                    act=d.qfrc_actuator.copy();passive=d.qfrc_passive.copy();bias=-d.qfrc_bias.copy()
                    smooth=d.qfrc_smooth.copy();constraints=d.qfrc_constraint.copy()
                    terms={'actuator':act,'passive':passive,'bias':bias,
                           'other_smooth':smooth-act-passive-bias,
                           'object_hand_contact':obj_force,'other_constraints':constraints-obj_force}
                    parts={k:np.linalg.solve(mass,v) for k,v in terms.items()}
                    predicted=sum(parts.values()); actual=(d.qvel-previous)/m.opt.timestep
                    total=np.linalg.solve(mass,smooth+constraints)
                    # Re-run only the numerical integration on isolated data copies
                    # at the saved pre-step pose and velocity. No physics/controller
                    # state used by the live simulation is changed.
                    def integrate(force):
                        temp=mujoco.MjData(m);mujoco.mj_copyData(temp,m,d)
                        temp.qpos[:]=previous_frame.qpos;temp.qvel[:]=previous
                        temp.time=t;temp.qfrc_smooth[:]=force;temp.qfrc_constraint[:]=0
                        mujoco.mj_implicit(m,temp)
                        return (temp.qvel-previous)/m.opt.timestep
                    zero=integrate(np.zeros(m.nv))
                    implicit_parts={k:integrate(v)-zero for k,v in terms.items()}
                    implicit_parts['integrator_baseline']=zero
                    implicit_sum=sum(implicit_parts.values())
                    exact=integrate(smooth+constraints)
                    captured.append(dict(parts=parts,predicted=predicted,total=total,
                                         qacc=d.qacc.copy(),actual=actual,contacts=found,
                                         nrows=nrows,contact_force=obj_force,
                                         implicit_parts=implicit_parts,implicit_sum=implicit_sum,exact=exact))
                return original(m,d,t,onset,close,previous,reference)
            kw['step_observer']=step
            return real(*a,**kw)
        with patch.object(contact_preview,'run_case',wrapper):
            trial=hold_contact_dense_trace.trial(model,args.seed,case,pos,vel,args.shape,policy)
        if len(captured)!=1:raise ValueError('First-contact observation missing')
        c=captured[0]
        for idx,dof in enumerate(dofs):
            rows.append(dict(policy=policy,joint=idx+1,
                             **{name:float(v[dof]) for name,v in c['implicit_parts'].items()},
                             sum_accel=float(c['implicit_sum'][dof]),
                             continuous_solver_qacc=float(c['qacc'][dof]),
                             finite_step_accel=float(c['actual'][dof])))
        for item in c['contacts']:contacts.append(dict(policy=policy,**item))
        err=float(np.max(np.abs(c['predicted']-c['qacc'])))
        arm_err=float(np.max(np.abs(c['predicted'][dofs]-c['qacc'][dofs])))
        diff=float(np.max(np.abs(c['predicted'][dofs]-c['actual'][dofs])))
        implicit_err=float(np.max(np.abs(c['implicit_sum'][dofs]-c['actual'][dofs])))
        repeat_err=float(np.max(np.abs(c['exact'][dofs]-c['actual'][dofs])))
        if implicit_err>1e-7 or repeat_err>1e-7 or not c['contacts']:
            raise AssertionError('Implicit replay or force decomposition failed validation')
        diagnostics.append(dict(policy=policy,held=trial['held'],qualified=trial['qualified'],
                                first_contact_s=trial['first_contact_s'],peak_accel=trial['peak_accel'],
                                hand_object_contacts=len(c['contacts']),selected_constraint_rows=c['nrows'],
                                max_mass_balance_error_all_dofs=err,max_mass_balance_error_arm=arm_err,
                                max_arm_integrator_gap=diff,max_implicit_sum_error=implicit_err,
                                max_implicit_replay_error=repeat_err))
        print(policy,'contacts',len(c['contacts']),'balance error',err,'integrator gap',diff,
              'implicit decomposition error',implicit_err,'replay',repeat_err,flush=True)
    save(args.output_dir/'joint_terms.csv',rows);save(args.output_dir/'contacts.csv',contacts)
    save(args.output_dir/'diagnostics.csv',diagnostics)


if __name__=='__main__':main()
