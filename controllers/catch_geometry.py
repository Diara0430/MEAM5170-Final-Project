"""Where on the hand, and with what palm pitch, the planner aims the catch.

`results/drop_timing` shows that the objects that actually fall (43 of 384 ``support``
throws) first touch the palm near the finger roots and then leave across the palm heel
(palm -x) or past the ring finger (palm -y) within about 0.2 s, while the fingers curl
from +x towards the palm. Two pre-contact changes follow the caging idea that fingers
should close behind the object's escape route (UCL caging gripper) and Baeuml et al.'s
treatment of the catch point and hand orientation as decision variables
(*Kinematically optimal catching a flying ball with a hand-arm system*, IROS 2010):

* ``capture_offset_mm``: shift the palm-frame point the intercept planner brings to the
  object (nominal ``[0, -55, -80]`` mm), e.g. towards the palm centre so the curling
  fingers sweep more of the object's path.
* ``heel_pitch_deg``: rotate the nominal palm orientation about the palm y axis so the heel
  (palm -x) side is raised; gravity then pushes the object towards the closing fingers.

Launches are unchanged (they aim at the nominal capture centre), so trials stay paired.
Only the planner, its contact checker and the arm filter's contact preview are patched.
"""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from controllers.catching_mpc import CatchingMPC
from controllers.contact_preview import ContactPreviewFilter
from controllers.intercept_planner import InterceptPlanner


def heel_rotation(pitch_deg):
    """Palm-frame rotation that raises the palm -x edge by ``pitch_deg``.

    The palm frame's +z points into the palm (the outward normal is -z). Rotating by -theta
    about +y sends -x towards -z, i.e. out of the palm and up when the palm faces up.
    """
    return Rotation.from_euler("y", -pitch_deg, degrees=True).as_matrix()


@contextmanager
def catch_geometry(capture_offset_mm=(0., 0.), heel_pitch_deg=0.):
    offset = np.r_[np.asarray(capture_offset_mm, float), 0.] / 1000.
    if offset.shape != (3,) or not np.isfinite(offset).all() or not np.isfinite(heel_pitch_deg):
        raise ValueError("capture_offset_mm must be two finite numbers and the pitch finite")
    if abs(heel_pitch_deg) > 30:
        raise ValueError("heel_pitch_deg must be within 30 degrees")
    planner_init, preview_init, mpc_init = InterceptPlanner.__init__, ContactPreviewFilter.__init__, CatchingMPC.__init__
    tilt = heel_rotation(heel_pitch_deg)

    def planner(self, *args, **kwargs):
        planner_init(self, *args, **kwargs)
        self.local_capture = self.local_capture + offset
        self.reach_bound += float(np.linalg.norm(offset))      # stays a conservative bound

    def preview(self, *args, **kwargs):
        preview_init(self, *args, **kwargs)
        self.offset = self.offset + offset

    def mpc(self, *args, **kwargs):
        mpc_init(self, *args, **kwargs)
        self.orientation = self.orientation @ tilt

    with patch.object(InterceptPlanner, "__init__", planner), \
         patch.object(ContactPreviewFilter, "__init__", preview), \
         patch.object(CatchingMPC, "__init__", mpc):
        yield
