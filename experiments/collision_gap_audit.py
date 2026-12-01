"""Observe post-contact collision-geometry distances on a separate MuJoCo data copy."""
import argparse
from pathlib import Path
from unittest.mock import patch
import mujoco
import numpy as np
from experiments import phase_loss_audit, matched_contact_audit
from experiments.contact_tangential_audit import ContactMotionAudit, NAMES
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from experiments.proximal_cushion_study import save
from scene_setup.scene import build_scene


CUTOFF=.10


def closest_group(model, data, projectile, geoms, cutoff=CUTOFF):
    """Return minimum signed geometry distance; cutoff means right-censored."""
    best=cutoff; best_geom=None
    for geom in geoms:
        distance=float(mujoco.mj_geomDistance(model,data,geom,projectile,cutoff,None))
        if not np.isfinite(distance):raise ValueError('Nonfinite geom distance')
        if distance < best:
            best=distance;best_geom=geom
    return best,best_geom,best_geom is None


class GapAudit(ContactMotionAudit):
    def __init__(self,model):
        super().__init__(model)
        self.scratch=mujoco.MjData(model);self.gaps=[];self.max_duration_s=.8
        projectile=self.mapping.projectile
        self.geoms={group:[] for group in (-1,0,1,2,3)}
        for geom,group in self.mapping.group.items():
            compatible=(model.geom_contype[geom]&model.geom_conaffinity[projectile] or
                        model.geom_contype[projectile]&model.geom_conaffinity[geom])
            if compatible:self.geoms[group].append(geom)
        if any(not v for v in self.geoms.values()):raise ValueError('Missing collidable group')
        if model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD):
            raise ValueError('Native CCD required for reliable distance measurement')

    def observe(self,model,data,t,onset,close,previous_velocity,reference):
        super().observe(model,data,t,onset,close,previous_velocity,reference)
        ms=1000.*(t-onset)
        step=round(ms/(1000.*model.opt.timestep))
        if ms>1000.*self.max_duration_s+1e-5 or step%5: return
        # Copy the full physics data first; distance queries cannot mutate the live simulation.
        mujoco.mj_copyData(self.scratch,model,data)
        item=dict(ms=round(ms,5),loaded_mask=self.rows[-1]['loaded_mask'])
        for group in (-1,0,1,2,3):
            name=NAMES[4 if group==-1 else group]
            distance,geom,censored=closest_group(model,self.scratch,self.mapping.projectile,self.geoms[group])
            item[name+'_distance_mm']=1000.*distance
            item[name+'_censored']=int(censored)
            item[name+'_geom_id']=geom
            matching=[float(c.dist) for c in data.contact if geom is not None and self.mapping.projectile in (c.geom1,c.geom2) and geom in (c.geom1,c.geom2)]
            item[name+'_solver_distance_mm']=1000.*min(matching) if matching else None
            short,_,short_censored=closest_group(model,self.scratch,self.mapping.projectile,self.geoms[group],.05)
            item[name+'_short_cutoff_mm']=1000.*short
            item[name+'_short_censored']=int(short_censored)
            item[name+'_cutoff_disagreement_mm']=None if short_censored or censored else 1000.*abs(distance-short)
        self.gaps.append(item)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--cases',nargs='+',type=int,required=True)
    p.add_argument('--shape',choices=('box','ball'),default='box',help='Ball is exploratory: inherited synthetic rotation observer')
    p.add_argument('--profile',choices=('normal','noisy'),required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--duration-s',type=float,default=.8,help='Maximum seconds after first contact, up to 2.3')
    a=p.parse_args()
    if not np.isfinite(a.duration_s) or not 0.<a.duration_s<=2.3:p.error('duration-s must be in (0, 2.3]')
    if len(set(a.cases))!=len(a.cases) or any(c not in range(8) for c in a.cases):p.error('Unique cases 0-7 required')
    a.output_dir.mkdir(parents=True,exist_ok=True)
    m=build_scene(a.shape)
    if a.shape=='ball':print('EXPLORATORY: inherited box-style synthetic orientation observation is not a validated sphere sensor',flush=True)
    if abs(m.opt.timestep-.002)>1e-12:raise ValueError('Expected 2 ms time step')
    center=capture_center(initial(m));captures=[];trials=[]
    for case,pos,vel,*_ in throws(center,m.opt.gravity,a.seed):
        if case not in a.cases:continue
        base,capture,_=matched_contact_audit.run_one(m,a.seed,case,pos,vel,a.profile,1.)
        eligible=bool(base['accepted'] and capture['first_contact'] is not None)
        captures.append(dict(seed=a.seed,case=case,profile=a.profile,shape=a.shape,eligible=int(eligible),
                             accepted=base['accepted'],first_contact_s=base['first_contact_s']))
        save(a.output_dir/'captures.csv',captures)
        if not eligible:print(case,'ineligible',flush=True);continue
        policies=('original','shadow','active','original_repeat')
        shift=(a.seed+case)%len(policies)
        for policy in policies[shift:]+policies[:shift]:
            observers=[]
            class Recorder(GapAudit):
                def __init__(self,model):
                    super().__init__(model);self.max_duration_s=a.duration_s;observers.append(self)
            # Repeat branch keeps original contact instrumentation only, to check observer effects.
            if policy!='original_repeat':
                with patch.object(phase_loss_audit,'ContactMotionAudit',Recorder):
                    row,trace,motion,joints=phase_loss_audit.run_branch(m,a.seed,case,pos,vel,a.profile,policy,capture,observation_s=a.duration_s)
            else:
                row,trace,motion,joints=phase_loss_audit.run_branch(m,a.seed,case,pos,vel,a.profile,policy,capture,observation_s=a.duration_s)
            diff=row['first_state_max_abs_diff']
            if diff is None or diff>1e-9 or row['first_contact_s']!=base['first_contact_s'] or not row['accepted']:
                raise AssertionError('First-contact mismatch')
            directory=a.output_dir/f'case_{case}';directory.mkdir(exist_ok=True)
            if observers and observers[0].gaps:save(directory/f'{policy}_gaps.csv',observers[0].gaps)
            if trace:save(directory/f'{policy}_digits.csv',trace)
            if motion:save(directory/f'{policy}_contact_dynamics.csv',motion)
            if joints:save(directory/f'{policy}_motion.csv',joints)
            trials.append(dict(seed=a.seed,case=case,profile=a.profile,shape=a.shape,policy=policy,held=row['held'],
                               qualified=row['qualified'],first_contact_s=row['first_contact_s'],
                               first_state_max_abs_diff=diff,deadline_misses=row['deadline_misses'],
                               gap_rows=len(observers[0].gaps) if observers else 0,
                               floor_s=row['floor_s'],finger_gap_after_settle_s=row['finger_gap_after_settle_s'],
                               over25_after_settle_s=row['over25_after_settle_s'],drift_mm=row['drift_mm']))
            save(a.output_dir/'trials.csv',trials)
            print(case,policy,'held',row['held'],'gap rows',len(observers[0].gaps) if observers else 0,flush=True)


if __name__=='__main__':main()
