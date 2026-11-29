"""Estimate object pose after detected contact from already-delivered camera frames."""
import numpy as np
from scipy.spatial.transform import Rotation


def contact_reset_prediction(position_frames, rotation_frames, contact_time, target_time, *, min_frames=3):
    """Discard pre-contact motion for velocity fitting; hold latest pose until ready.

    Frames must already have passed the sensor delivery queue. `contact_time` is
    the timestamp of a completed-step contact event, not a future collision time.
    """
    if min_frames < 2 or not position_frames or not rotation_frames:
        raise ValueError('Need delivered position and rotation frames and min_frames >= 2')
    pos = [(t,p) for t,p in position_frames if t > contact_time+1e-9]
    ori = [(t,r) for t,r in rotation_frames if t > contact_time+1e-9][-4:]
    pos = pos[-4:]
    ready = len(pos) >= min_frames and len(ori) >= min_frames
    if not ready:
        return np.asarray(position_frames[-1][1]).copy(), rotation_frames[-1][1], False
    times = np.array([t for t,_ in pos]); values = np.array([p for _,p in pos])
    centered = times-times.mean()
    if centered @ centered <= 1e-15:
        raise ValueError('Distinct position timestamps required')
    velocity = centered @ values / (centered @ centered)
    center = values.mean(axis=0)+(target_time-times.mean())*velocity
    reference_time, reference = ori[-1]
    t = np.array([stamp-reference_time for stamp,_ in ori])
    vectors = np.array([(reference.inv()*r).as_rotvec() for _,r in ori])
    tc = t-t.mean()
    if tc @ tc <= 1e-15:
        raise ValueError('Distinct orientation timestamps required')
    angular_velocity = tc @ vectors / (tc @ tc)
    intercept = vectors.mean(axis=0)-t.mean()*angular_velocity
    predicted = reference*Rotation.from_rotvec(intercept+(target_time-reference_time)*angular_velocity)
    return center, predicted, True
