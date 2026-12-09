"""Replay recorded 2 ms actuator commands at finer MuJoCo physics timesteps.

Open-loop physics diagnostic; not a full closed-loop or real-time validation.
"""
import argparse,csv,json,platform,sys,time
from importlib import metadata
from pathlib import Path
from unittest.mock import patch
import mujoco
import numpy as np


def save(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def relative(model,data):
    palm=data.body('hand/palm_lower');obj=data.body('projectile')
    return palm.xmat.reshape(3,3).T@(obj.xpos-palm.xpos)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,default=[21042,21045]);p.add_argument('--cases',nargs='+',type=int,default=[1])
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args()
    if any(x<0 for x in args.seeds) or any(x not in range(8) for x in args.cases) or len(set(args.seeds))!=len(args.seeds) or len(set(args.cases))!=len(args.cases):p.error('Use unique nonnegative seeds and cases 0–7')
    args.output_dir.mkdir(parents=True,exist_ok=False)
    from controllers import timing
    from experiments import matched_contact_audit,phase_loss_audit
    from experiments.intercept_tracking import initial
    from experiments.observed_long_arc import capture_center,throws
    from experiments.static_grasp import contacts_with
    from scene_setup.scene import build_scene
    timing.set_mode('fixed');model=build_scene('box');model.opt.timestep=.002
    center=capture_center(initial(model));projectile=model.geom('projectile').id;floor=model.geom('floor').id;palm=model.body('hand/palm_lower').id
    hand={i for i,b in enumerate(model.geom_bodyid) if (model.body(b).name or '').startswith('hand/')}
    fingers={i for i in hand if model.geom_bodyid[i]!=palm}
    arm_dofs=[int(model.joint(f'joint{i}').dofadr[0]) for i in range(1,8)]
    info=dict(seeds=args.seeds,cases=args.cases,physics_steps_ms=[2.,1.,.5],command_period_ms=2.,
              snapshot_s_after_contact=.3,nominal_hold_s=2.,capture_timing='fixed',python=sys.version,platform=platform.platform(),
              packages={n:metadata.version(n) for n in ('numpy','scipy','mujoco','osqp')},
              note='Open-loop sample-and-hold replay; all original actuator controls and applied forces replay every 2 ms; no live controller or sensor feedback. Initial full MjData copied in memory; serialized snapshots do not include all internal state.')
    (args.output_dir/'metadata.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    captures=[];summary=[]
    for seed in args.seeds:
        for case,pos,vel,*_ in throws(center,model.opt.gravity,seed):
            if case not in args.cases:continue
            model.opt.timestep=.002;base,plan_capture,_=matched_contact_audit.run_one(model,seed,case,pos,vel,'normal',1.)
            eligible=bool(base['accepted'] and plan_capture['first_contact'] is not None)
            captures.append(dict(seed=seed,case=case,accepted=base['accepted'],contact_s=base['first_contact_s'],held=base['held'],eligible=int(eligible)))
            save(args.output_dir/'captures.csv',captures)
            if not eligible:print(f'{seed}/{case}: ineligible',flush=True);continue
            folder=args.output_dir/f'seed{seed}_case{case}';folder.mkdir()
            before=matched_contact_audit.DigitAudit.record;state={'clone':None,'time':None};tape=[]
            def observer(self,m,d,inf,observer,tracker):
                before(self,m,d,inf,observer,tracker)
                onset=inf['first_contact_s']
                if onset is None:return
                if state['clone'] is None and float(d.time)-onset>=.3-1e-9:
                    clone=mujoco.MjData(m);mujoco.mj_copyData(clone,m,d)
                    state.update(clone=clone,time=float(d.time))
                elif state['clone'] is not None and float(d.time)>state['time']+1e-9:
                    tape.append(dict(time=float(d.time),ctrl=d.ctrl.copy(),qfrc=d.qfrc_applied.copy(),
                                     xfrc=d.xfrc_applied.copy(),qpos=d.qpos.copy(),qvel=d.qvel.copy(),
                                     act=d.act.copy(),qacc_warmstart=d.qacc_warmstart.copy()))
            with patch.object(matched_contact_audit.DigitAudit,'record',observer):
                row,_,_,_=phase_loss_audit.run_branch(model,seed,case,pos,vel,'normal','original',plan_capture,observation_s=2.3)
            if state['clone'] is None or len(tape)!=1000:
                raise RuntimeError(f'Incomplete 2 s control tape: {seed}/{case}: {len(tape)} samples')
            if row['first_state_max_abs_diff'] is None or row['first_state_max_abs_diff']>1e-9 or row['first_contact_s']!=base['first_contact_s']:
                raise AssertionError('First-contact mismatch')
            for i,frame in enumerate(tape):
                if abs(frame['time']-(state['time']+(i+1)*.002))>1e-8:raise AssertionError('Control sample time mismatch')
            snap=state['clone'];fields=('qpos','qvel','act','ctrl','qacc_warmstart','qfrc_applied','xfrc_applied')
            arrays={'snapshot_'+key:np.asarray(getattr(snap,key)).copy() for key in fields}
            arrays.update(snapshot_time=np.array(state['time']))
            for key in ('time','ctrl','qfrc','xfrc','qpos','qvel','act','qacc_warmstart'):
                arrays['reference_'+key]=np.asarray([x[key] for x in tape])
            np.savez_compressed(folder/'recorded_tape.npz',**arrays)
            save(folder/'capture_score.csv',[row])
            for physics_ms in (2.,1.,.5):
                dt=physics_ms/1000;substeps=round(.002/dt)
                if abs(substeps*dt-.002)>1e-12:raise ValueError('Timestep must divide 2 ms')
                model.opt.timestep=dt;data=mujoco.MjData(model);mujoco.mj_copyData(data,model,snap)
                origin=relative(model,data).copy();max_drift=0.;floor_hit=False;gap_steps=0;max_acc=0.;trace=[];qerr=verr=0.;step_us=[]
                for i,frame in enumerate(tape):
                    data.ctrl[:]=frame['ctrl'];data.qfrc_applied[:]=frame['qfrc'];data.xfrc_applied[:]=frame['xfrc']
                    for sub in range(substeps):
                        previous=data.qvel[arm_dofs].copy();start=time.perf_counter_ns();mujoco.mj_step(model,data);step_us.append((time.perf_counter_ns()-start)/1000.)
                        max_acc=max(max_acc,float(np.max(np.abs(data.qvel[arm_dofs]-previous)))/dt)
                        touching=contacts_with(data,projectile);floor_hit |= floor in touching;gap_steps += int(not bool(touching&fingers))
                        mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data)
                        max_drift=max(max_drift,1000.*float(np.linalg.norm(relative(model,data)-origin)))
                    if abs(float(data.time)-frame['time'])>1e-8:raise AssertionError('Replay time mismatch')
                    qerr=max(qerr,float(np.max(np.abs(data.qpos-frame['qpos']))));verr=max(verr,float(np.max(np.abs(data.qvel-frame['qvel']))))
                    rel=relative(model,data)
                    trace.append(dict(time_from_snapshot_s=round((i+1)*.002,6),drift_max_mm=max_drift,
                                      relative_x_mm=1000*float(rel[0]),relative_y_mm=1000*float(rel[1]),relative_z_mm=1000*float(rel[2]),
                                      finger_contact=int(bool(touching&fingers)),floor=int(floor_hit),max_arm_acceleration_rad_s2=max_acc))
                if physics_ms==2. and (qerr>1e-9 or verr>1e-9):
                    raise AssertionError(f'2ms open-loop replay failed to reproduce capture: {seed}/{case}, q={qerr}, v={verr}')
                save(folder/f'replay_{physics_ms:g}ms.csv',trace)
                summary.append(dict(seed=seed,case=case,physics_ms=physics_ms,control_period_ms=2.,steps=len(tape)*substeps,
                    duration_s=len(tape)*.002,original_held=row['held'],original_qualified=row['qualified'],
                    max_drift_mm=max_drift,floor=int(floor_hit),finger_gap_substeps=gap_steps,
                    post_snapshot_peak_arm_accel_rad_s2=max_acc,max_qpos_difference_from_record=qerr,max_qvel_difference_from_record=verr,
                    physics_step_median_us=float(np.median(step_us)),physics_step_p95_us=float(np.percentile(step_us,95))))
                save(args.output_dir/'summary.csv',summary)
                print(f'{seed}/{case} physics={physics_ms:g}ms: drift={max_drift:.2f} mm, qdiff={qerr:.3g}, vdiff={verr:.3g}, gaps={gap_steps}',flush=True)
            model.opt.timestep=.002
    print(f'Captured {len(captures)} conditions and completed {len(summary)} replay branches',flush=True)

if __name__=='__main__':main()
