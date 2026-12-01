"""Track local material coordinates across consecutive modeled contact patches."""
import argparse
import csv
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
from experiments import hold_contact_dense_trace
from experiments.contact_tangential_audit import ContactMotionAudit
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from controllers import timing
from scene_setup.scene import build_scene


MATCH_RADIUS_M=.002


def associate(previous, current, radius=MATCH_RADIUS_M):
    """One-to-one greedy association using both bodies' local coordinates."""
    edges=[]
    for i,old in enumerate(previous):
        for j,new in enumerate(current):
            if old['geom'] != new['geom']:continue
            do=float(np.linalg.norm(old['object_local']-new['object_local']))
            dh=float(np.linalg.norm(old['hand_local']-new['hand_local']))
            if do<=radius and dh<=radius:
                edges.append((max(do,dh),i,j))
    assigned={};used=set()
    for _,i,j in sorted(edges):
        if i not in used and j not in assigned:
            assigned[j]=i
            used.add(i)
    return assigned


def tangent_anchor_separation(object_pos, object_R, hand_pos, hand_R,
                              anchor_object, anchor_hand, normal):
    object_point=object_pos+object_R@anchor_object
    hand_point=hand_pos+hand_R@anchor_hand
    difference=object_point-hand_point
    return float(np.linalg.norm(difference-normal*np.dot(normal,difference)))


class MaterialAudit(ContactMotionAudit):
    def __init__(self,model):
        super().__init__(model)
        self.previous=[]
        self.records=[]
        self.next_id=0

    def observe(self,model,data,t,onset,close,velocity,reference):
        super().observe(model,data,t,onset,close,velocity,reference)
        ms=1000*(t-onset)
        if ms<400.-1e-7 or ms>1600.+1e-7:return
        obj=data.body('projectile')
        obj_R=obj.xmat.reshape(3,3)
        current=[]
        force=np.empty(6)
        for i,c in enumerate(data.contact):
            if self.mapping.projectile not in (c.geom1,c.geom2) or c.efc_address<0:continue
            other=c.geom2 if c.geom1==self.mapping.projectile else c.geom1
            group=self.mapping.group.get(other)
            if group is None:continue
            mujoco.mj_contactForce(model,data,i,force)
            if force[0]<.02:continue
            body=data.body(int(model.geom_bodyid[other]))
            hand_R=body.xmat.reshape(3,3)
            current.append(dict(group=group,geom=other,body=int(model.geom_bodyid[other]),
                object_local=obj_R.T@(c.pos-obj.xpos),hand_local=hand_R.T@(c.pos-body.xpos),
                normal=c.frame[:3].copy(),normal_N=float(force[0])))
        matches=associate(self.previous,current)
        for j,c in enumerate(current):
            if j in matches:
                old=self.previous[matches[j]]
                patch_id=old['patch_id'];age=old['age']+1
                anchor_object=old['anchor_object'];anchor_hand=old['anchor_hand']
            else:
                patch_id=self.next_id;self.next_id+=1;age=1
                anchor_object=c['object_local'].copy();anchor_hand=c['hand_local'].copy()
            body=data.body(c['body'])
            tangent=tangent_anchor_separation(obj.xpos,obj_R,body.xpos,body.xmat.reshape(3,3),
                                               anchor_object,anchor_hand,c['normal'])
            c.update(patch_id=patch_id,age=age,anchor_object=anchor_object,anchor_hand=anchor_hand)
            self.records.append(dict(ms=round(ms,5),group=c['group'],geom=c['geom'],
                patch_id=patch_id,age_steps=age,matched=int(j in matches),normal_N=c['normal_N'],
                anchor_tangent_mm=1000*tangent,
                object_migration_mm=1000*float(np.linalg.norm(c['object_local']-anchor_object)),
                finger_migration_mm=1000*float(np.linalg.norm(c['hand_local']-anchor_hand))))
        self.previous=current


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--case',type=int,required=True)
    p.add_argument('--shape',choices=('box','rock'),required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True);timing.set_mode('fixed')
    model=build_scene(a.shape);center=capture_center(initial(model))
    case,pos,vel,*_=next(x for x in throws(center,model.opt.gravity,a.seed) if x[0]==a.case)
    hold_contact_dense_trace.TRACE_ROOT=a.output_dir
    rows=[]
    for policy in ('shadow','active','shadow_repeat'):
        audits=[]
        def factory(m):
            obj=MaterialAudit(m);audits.append(obj);return obj
        with patch.object(hold_contact_dense_trace,'ContactMotionAudit',factory):
            result=hold_contact_dense_trace.trial(model,a.seed,case,pos,vel,a.shape,policy)
        if len(audits)!=1:raise ValueError('Unexpected observer count')
        if audits[0].records:
            with (a.output_dir/(policy+'_patches.csv')).open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=audits[0].records[0]);w.writeheader();w.writerows(audits[0].records)
        result['patch_rows']=len(audits[0].records)
        rows.append(result)
        print(a.seed,a.shape,case,policy,'held',result['held'],'patches',result['patch_rows'],flush=True)
    with (a.output_dir/'trials.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


if __name__=='__main__':main()
