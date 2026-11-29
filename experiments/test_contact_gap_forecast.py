"""Check point-to-volume distance and bounded joint-state extrapolation."""
import unittest
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.contact_gap_forecast import point_box_gap, integrate_robot
from scene_setup.scene import build_scene


class ContactGapTest(unittest.TestCase):
    def test_inside_and_rotated_outside(self):
        rot=Rotation.from_euler('z',90,degrees=True)
        self.assertEqual(point_box_gap([0,0,0],[0,0,0],rot,[.032,.021,.017]),0.)
        self.assertAlmostEqual(point_box_gap([0,.052,0],[0,0,0],rot,[.032,.021,.017]),.020)

    def test_joint_extrapolation_clips_without_mutating_input(self):
        m=build_scene('box');d=mujoco.MjData(m)
        for j in range(m.njnt):
            if m.jnt_limited[j] and m.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE,mujoco.mjtJoint.mjJNT_SLIDE):
                d.qpos[m.jnt_qposadr[j]]=np.mean(m.jnt_range[j])
        joint=m.joint('joint1').id;qa=m.jnt_qposadr[joint];va=m.jnt_dofadr[joint]
        upper=m.jnt_range[joint,1];d.qpos[qa]=upper-.01;d.qvel[va]=1.
        original=d.qpos.copy();future,clipped=integrate_robot(m,d.qpos,d.qvel,.05)
        self.assertAlmostEqual(future[qa],upper);self.assertGreaterEqual(clipped,1)
        np.testing.assert_array_equal(d.qpos,original)
        with self.assertRaises(ValueError):integrate_robot(m,d.qpos,d.qvel,-.01)


if __name__=='__main__':unittest.main()
