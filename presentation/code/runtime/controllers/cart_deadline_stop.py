"""Reference-level braking candidate for an opt-in cart deadline guard."""
import numpy as np
from scipy.interpolate import BPoly


def stopping_curve(position, velocity, now, deadline, bounds, speed_limit, accel_limit):
    """Return a sampled-feasible smooth stopping reference, or None.

    Bounds apply to the reference, not measured future motion. The target is half the
    current velocity times the duration; this is a candidate, not a reachability proof.
    """
    p=np.asarray(position,float);v=np.asarray(velocity,float);bounds=np.asarray(bounds,float)
    if p.shape!=(2,) or v.shape!=(2,) or bounds.shape!=(2,2) or not np.isfinite(np.r_[p,v,bounds.ravel(),now,deadline,speed_limit,accel_limit]).all():
        raise ValueError('Invalid stopping state')
    if speed_limit<=0 or accel_limit<=0 or deadline<=now: return None
    available=deadline-now
    if available < .02:return None
    for duration in np.linspace(.02,available,81):
        end=p+.5*v*duration;z=np.zeros(2)
        curve=BPoly.from_derivatives([now,now+duration],[[p,v,z],[end,z,z]])
        t=np.linspace(now,now+duration,81);q=curve(t);speed=curve.derivative()(t);accel=curve.derivative(2)(t)
        if (np.all(q>=bounds[:,0]-1e-9) and np.all(q<=bounds[:,1]+1e-9)
                and np.max(np.linalg.norm(speed,axis=1))<=speed_limit+1e-9
                and np.max(np.linalg.norm(accel,axis=1))<=accel_limit+1e-9):
            return curve
    return None
