"""Measure compiled MuJoCo hand parameters and the effective hand–object contacts."""

import json
from pathlib import Path

import mujoco
import numpy as np

from scene_setup.mobile_scene import build_mobile_scene
from scene_setup.scene import build_scene


RUNS = Path(__file__).resolve().parents[1] / 'runs'
MASK_MODES = ('full20', 'tips20_rest4', 'full10', 'fingers30')
FACTORS = {'full20': (1.,1.), 'finger_k75': (.75,1.),
           'finger_b125': (1.,1.25), 'finger_k75_b125': (.75,1.25)}
MODES = tuple(dict.fromkeys((*MASK_MODES,*FACTORS)))


def collision_bodies(model):
    hand = {}
    for geom, body_id in enumerate(model.geom_bodyid):
        name = model.body(int(body_id)).name or ''
        if name.startswith('hand/') and (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            hand[geom] = name
    if len(hand) != 17 or sum('fingertip' in name for name in hand.values()) != 4:
        raise ValueError('The material mask does not match the 17 LEAP collision meshes')
    return hand


def configure(model, mode):
    if mode not in MODES:
        raise ValueError(f'Unknown hand material {mode}')
    hand = collision_bodies(model)
    ids = list(hand)
    values=np.tile([.020,1.],(len(ids),1))
    if mode in FACTORS:
        k_ratio,b_ratio=FACTORS[mode]
        obj=model.geom('projectile').id
        if (not np.array_equal(model.geom_solref[obj],[.02,1.])
                or not np.all(model.geom_solmix[ids]==model.geom_solmix[obj])
                or not np.all(model.geom_priority[ids]==model.geom_priority[obj])
                or not np.all(model.geom_solimp[ids]==model.geom_solimp[obj]) or model.npair):
            raise ValueError('The specified material factors require equal baseline solver mixing')
        # At fixed solimp and residual, b scales as 1/tau and k as 1/(tau*zeta)^2.
        # Under equal weighting the hand value is twice the desired effective
        # pair reference minus the projectile's unchanged reference.
        effective=np.array([.020/b_ratio,b_ratio/np.sqrt(k_ratio)])
        for i,g in enumerate(ids):
            if hand[g]!='hand/palm_lower':
                values[i]=2*effective-model.geom_solref[obj]
    else:
        values[:,0] = {
        'full20': [.020] * len(ids),
        'tips20_rest4': [.020 if 'fingertip' in hand[g] else .004 for g in ids],
        'full10': [.010] * len(ids),
        'fingers30': [.020 if hand[g] == 'hand/palm_lower' else .030 for g in ids],
        }[mode]
    # The control and the virtual material share the compiled physical model. The
    # projectile, friction, solver impedance, geometry and gravity remain as loaded.
    before = model.geom_solref[ids]
    if not (np.all(before == [.020,1.]) or np.array_equal(before, values)):
        raise ValueError('Unrecognized preexisting hand contact settings')
    if mode != 'full20':
        model.geom_solref[ids] = values
    return hand


def contact_fixture(model, hand):
    ball = model.geom('projectile').id
    state = mujoco.MjData(model)
    mujoco.mj_forward(model, state)
    centers = state.geom_xpos.copy()
    rotations = state.geom_xmat.copy().reshape(-1,3,3)
    rows = []
    for geom, body in hand.items():
        # Synthetic, stationary overlap isolates the solver mixing rule for this mesh.
        mesh=model.geom_dataid[geom]
        first=int(model.mesh_vertadr[mesh])
        vertices=model.mesh_vert[first:first+model.mesh_vertnum[mesh]]
        # Use a real collision-mesh surface vertex. A deeply embedded sphere at
        # the center of a mesh does not always produce a native contact point.
        for vertex in vertices[::max(1,len(vertices)//12)]:
            state.joint('flight').qpos[:3] = centers[geom]+rotations[geom]@vertex
            mujoco.mj_forward(model, state)
            contacts=[c for c in state.contact if {int(c.geom1),int(c.geom2)}=={geom,ball}]
            if contacts:
                break
        if not contacts:
            raise ValueError(f'No native hand–object contact in the {body} overlap fixture')
        samples = np.unique(np.asarray([c.solref.copy() for c in contacts]), axis=0)
        if len(samples) != 1:
            raise ValueError('A single material pair generated inconsistent solver references')
        tau,zeta=samples[0]
        contact=contacts[0]
        if contact.efc_address<0:
            raise ValueError('The native probe needs a solver-active normal constraint')
        k,b,impedance,_=state.efc_KBIP[contact.efc_address]
        rows.append(dict(body=body,geometry_id=geom,contact_count=len(contacts),
            hand_geom_solref=model.geom_solref[geom].tolist(),effective_solref=samples[0].tolist(),
            effective_normal_stiffness_ratio_same_penetration=float((.020/(tau*zeta))**2),
            effective_normal_damping_ratio_to_baseline=float(.020/tau),
            native_dist_m=float(contact.dist),native_efc_K=float(k),native_efc_B=float(b),
            native_impedance=float(impedance),
            effective_friction=contacts[0].friction.tolist(),effective_solimp=contacts[0].solimp.tolist(),
            hand_geom_solmix=float(model.geom_solmix[geom]),hand_geom_priority=int(model.geom_priority[geom])))
    return rows


def audit():
    report=dict(mujoco_version=mujoco.mj_versionString(),
        definition='solref[0] in seconds with positive solref and unchanged damping ratio. Numeric material analogue only, no added mesh or physical thickness.',
        methods='Place the actual projectile into each hand collision mesh and read native mjContact after mj_forward. No simulation step or tracking controller.',
        documentation='https://mujoco.readthedocs.io/en/stable/modeling.html#contact-parameters',
        scenes={})
    builders = {'fixed_sphere':lambda:build_scene('ball',previous_ball=True),
                'cart_sphere':lambda:build_mobile_scene(previous_ball=True),'fixed_cuboid':lambda:build_scene('box')}
    for scene,builder in builders.items():
        model=builder()
        ref=model.geom_solref.copy()
        ball=model.geom('projectile').id
        item=dict(step_s=model.opt.timestep,explicit_contact_pairs=model.npair,projectile_solref=ref[ball].tolist(),
            projectile_solmix=float(model.geom_solmix[ball]),projectile_priority=int(model.geom_priority[ball]),
            projectile_friction=model.geom_friction[ball].tolist(),material_modes={})
        for mode in MODES:
            model.geom_solref[:]=ref
            hand=configure(model,mode)
            if not set(np.flatnonzero(np.any(model.geom_solref!=ref,axis=1))).issubset(hand):
                raise ValueError('The numeric material changed a non-hand parameter')
            rows=contact_fixture(model,hand)
            if mode in FACTORS:
                stock=rows if mode=='full20' else item['material_modes']['full20']['contacts']
                for row,original in zip(rows,stock,strict=True):
                    target=(1.,1.) if row['body']=='hand/palm_lower' else FACTORS[mode]
                    if row['body']!=original['body'] or abs(row['native_dist_m']-original['native_dist_m'])>1e-12:
                        raise ValueError('Compared different normal contact constraints')
                    actual=[row['native_efc_K']/original['native_efc_K'],row['native_efc_B']/original['native_efc_B']]
                    if not np.allclose(actual,target):
                        raise ValueError(f'Native MuJoCo K/B ratios differ: {actual} vs {target}')
                    row['native_KB_ratios']=actual
                    if not np.allclose([row['effective_normal_stiffness_ratio_same_penetration'],
                                        row['effective_normal_damping_ratio_to_baseline']],target):
                        raise ValueError('The compiled contact does not realize the specified k,b factors')
            effective=sorted({r['effective_solref'][0] for r in rows})
            item['material_modes'][mode]=dict(effective_time_constants_s=effective,contacts=rows)
        model.geom_solref[:]=ref
        hand=configure(model,'tips20_rest4')
        # Isolate how another implementation could obtain literal 4 ms contacts
        # from the same written hand values. This is a static diagnostic only.
        model.geom_priority[list(hand)]=int(model.geom_priority[ball])+1
        probe=contact_fixture(model,hand)
        item['higher_hand_priority_fixture']=dict(hand_setting='tips20_rest4',
            effective_time_constants_s=sorted({r['effective_solref'][0] for r in probe}),
            source='only this diagnostic clone has a higher hand priority',contacts=probe)
        report['scenes'][scene]=item
    return report


if __name__=='__main__':
    output=audit()
    (RUNS/'single_arm_hand_material_values.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(output['mujoco_version'],{k:{m:v['effective_time_constants_s'] for m,v in x['material_modes'].items()}
                                       for k,x in output['scenes'].items()})
