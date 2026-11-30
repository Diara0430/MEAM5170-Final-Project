"""Offline gravity-wrench feasibility under simplified loaded point contacts.

This geometric diagnostic is not the live controller. It ignores inertial loads,
actuator feasibility, contact force regulation, and contact torques. Its friction
polygon and assumed normal-force cap are extra restrictions, so its result is
neither a sufficient nor a necessary test of a dynamic catch.
"""
import numpy as np
from scipy.optimize import linprog


def gravity_wrench(contacts,mass,gravity,radius,normal_cap,friction_scale=1.):
    """Minimize max componentwise wrench residual normalized by mg and mg*radius.

    Contact basis columns are world-frame [normal, tangent1, tangent2] directed
    as force on the object. Four rays form an inscribed anisotropic friction cone.
    """
    mass=float(mass);gravity=np.asarray(gravity,dtype=float);radius=float(radius)
    if (gravity.shape!=(3,) or not np.isfinite(gravity).all() or not np.isfinite(mass)
        or not np.isfinite(radius) or mass<=0 or radius<=0 or np.linalg.norm(gravity)<1e-12
        or not np.isfinite(normal_cap) or normal_cap<=0 or not np.isfinite(friction_scale)
        or not 0<=friction_scale<=1):raise ValueError('Invalid wrench diagnostic parameters')
    weight=mass*float(np.linalg.norm(gravity));desired=np.r_[-mass*gravity,np.zeros(3)]
    scale=np.r_[np.full(3,weight),np.full(3,weight*radius)]
    if not contacts:
        return dict(status='no_loaded_contact',normalized_residual=1.,force_residual_N=weight,
                    torque_residual_Nm=0.,within_tolerance=0)
    blocks=[]
    for c in contacts:
        r=np.asarray(c['offset'],dtype=float);basis=np.asarray(c['basis'],dtype=float)
        mu=np.asarray(c['mu'],dtype=float)*friction_scale
        if (r.shape!=(3,) or basis.shape!=(3,3) or mu.shape!=(2,) or not np.isfinite(r).all()
            or not np.isfinite(basis).all() or not np.isfinite(mu).all() or np.any(mu<0)
            or not np.allclose(basis.T@basis,np.eye(3),rtol=0.,atol=1e-5)):
            raise ValueError('Invalid contact position, basis or friction')
        normal,t1,t2=basis.T
        rays=np.column_stack((normal+mu[0]*t1,normal-mu[0]*t1,
                              normal+mu[1]*t2,normal-mu[1]*t2))
        blocks.append(np.vstack((rays,np.cross(np.broadcast_to(r,(4,3)),rays.T).T)))
    wrench=np.hstack(blocks);scaled=wrench/scale[:,None];target=desired/scale;n=wrench.shape[1]
    # 各接触四条锥边权重之和即法向力；t 是六个归一化残差的最大值。
    cap=np.zeros((len(contacts),n+1))
    for i in range(len(contacts)):cap[i,4*i:4*i+4]=1.
    A=np.vstack((np.column_stack((scaled,-np.ones(6))),np.column_stack((-scaled,-np.ones(6))),cap))
    bounds=np.r_[target,-target,np.full(len(contacts),normal_cap)]
    objective=np.r_[np.zeros(n),1.]
    result=linprog(objective,A_ub=A,b_ub=bounds,bounds=(0.,None),method='highs')
    if not result.success:
        return dict(status=f'solver_{result.status}',normalized_residual=None,force_residual_N=None,
                    torque_residual_Nm=None,within_tolerance=None)
    error=wrench@result.x[:n]-desired
    return dict(status='solved',normalized_residual=float(result.x[-1]),
                force_residual_N=float(np.linalg.norm(error[:3])),torque_residual_Nm=float(np.linalg.norm(error[3:])),
                within_tolerance=int(result.x[-1]<=1e-5))
