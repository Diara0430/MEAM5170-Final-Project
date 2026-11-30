"""Record matched cuboid contact geometry and point velocities; observer only."""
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


def separating_speed(relative_velocity, normal, object_is_geom2):
    # Positive means the object and the hand are separating along the contact normal.
    direction = np.asarray(normal) * (1. if object_is_geom2 else -1.)
    return float(np.dot(relative_velocity, direction))


class DetailAudit(ContactMotionAudit):
    def __init__(self, model):
        super().__init__(model)
        self.details = []

    def observe(self, model, data, t, onset, close, previous_velocity, reference):
        super().observe(model, data, t, onset, close, previous_velocity, reference)
        ms = 1000. * (t - onset)
        if ms > 300.00001:
            return
        force = np.empty(6)
        jo = np.empty((3, model.nv))
        jh = np.empty((3, model.nv))
        for i, c in enumerate(data.contact):
            if self.mapping.projectile not in (c.geom1, c.geom2) or c.efc_address < 0:
                continue
            object_second = c.geom2 == self.mapping.projectile
            other = c.geom1 if object_second else c.geom2
            group = self.mapping.group.get(other)
            if group is None:
                continue
            mujoco.mj_contactForce(model, data, i, force)
            if force[0] < .02:
                continue
            mujoco.mj_jac(model, data, jo, None, c.pos, self.object_body)
            mujoco.mj_jac(model, data, jh, None, c.pos, model.geom_bodyid[other])
            velocity = (jo - jh) @ previous_velocity
            normal = np.asarray(c.frame[:3]) * (1. if object_second else -1.)
            obj = data.body('projectile')
            local = obj.xmat.reshape(3, 3).T @ (c.pos - obj.xpos)
            self.details.append(dict(ms=round(ms, 5), group=NAMES[4 if group == -1 else group],
                geom=mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other) or str(other),
                normal_N=float(force[0]), distance_m=float(c.dist),
                separating_m_s=separating_speed(velocity, c.frame[:3], object_second),
                tangent_m_s=float(np.linalg.norm(velocity - normal * np.dot(velocity, normal))),
                object_x_m=float(local[0]), object_y_m=float(local[1]), object_z_m=float(local[2]),
                world_nx=float(normal[0]), world_ny=float(normal[1]), world_nz=float(normal[2])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--case', type=int, required=True)
    p.add_argument('--profile', choices=('normal','noisy'), required=True)
    p.add_argument('--captures', type=int, default=2)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    if a.captures < 1 or a.case not in range(8): p.error('Invalid capture count or case')
    a.output_dir.mkdir(parents=True, exist_ok=True)
    m = build_scene('box')
    if abs(m.opt.timestep - .002) > 1e-12: raise ValueError('This audit assumes a 2 ms step')
    center = capture_center(initial(m))
    case, pos, vel, *_ = next(x for x in throws(center,m.opt.gravity,a.seed) if x[0] == a.case)
    trials = []; captures = []
    policies = ('original','shadow','active','original_repeat')
    for attempt in range(a.captures):
        base, capture, _ = matched_contact_audit.run_one(m,a.seed,case,pos,vel,a.profile,1.)
        eligible = bool(base['accepted'] and capture['first_contact'] is not None)
        captures.append(dict(capture=attempt+1,accepted=base['accepted'],eligible=int(eligible),first_contact_s=base['first_contact_s']))
        save(a.output_dir/'captures.csv', captures)
        if not eligible:
            print('capture',attempt+1,'ineligible',flush=True);continue
        folder = a.output_dir / f'capture_{attempt+1}'; folder.mkdir(exist_ok=True)
        shift = (a.seed + a.case + attempt) % len(policies)
        for policy in policies[shift:] + policies[:shift]:
            observers=[]
            class RecordingAudit(DetailAudit):
                def __init__(self,model):
                    super().__init__(model); observers.append(self)
            with patch.object(phase_loss_audit,'ContactMotionAudit',RecordingAudit):
                row,trace,motion,joints=phase_loss_audit.run_branch(m,a.seed,case,pos,vel,a.profile,policy,capture)
            diff=row['first_state_max_abs_diff']
            if diff is None or diff > 1e-9 or row['first_contact_s'] != base['first_contact_s'] or not row['accepted']:
                raise AssertionError(f'First-contact mismatch: {policy} {diff}')
            details=observers[0].details
            trials.append(dict(capture=attempt+1,policy=policy,held=row['held'],qualified=row['qualified'],
                               first_contact_s=row['first_contact_s'],first_state_max_abs_diff=diff,
                               deadline_misses=row['deadline_misses'],contact_rows=len(details)))
            if details: save(folder/f'{policy}_contacts.csv',details)
            if trace: save(folder/f'{policy}_digits.csv',trace)
            if joints: save(folder/f'{policy}_joints.csv',joints)
            save(a.output_dir/'trials.csv',trials)
            print('capture',attempt+1,policy,'held',row['held'],'contacts',len(details),flush=True)


if __name__ == '__main__': main()
