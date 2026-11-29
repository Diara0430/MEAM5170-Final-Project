"""Check that empty hand-object contact is not reported as support or friction."""
import unittest
import mujoco
from experiments.matched_contact_audit import DigitAudit
from scene_setup.scene import build_scene


class DigitAuditTest(unittest.TestCase):
    def test_separated_object_has_no_contact_or_opposition(self):
        model=build_scene('box');data=mujoco.MjData(model)
        data.joint('flight').qpos[:]=[4,4,4,1,0,0,0]
        data.time=.4;mujoco.mj_forward(model,data)
        audit=DigitAudit(model)
        info=dict(first_contact_s=0.,floor=False,finger_contact=False,drift_mm=0.)
        audit.record(model,data,info,None,None)
        frame=audit.frames[0];summary=audit.contact_summary()
        self.assertEqual(frame['loaded_mask'],0)
        self.assertEqual(frame['finger_mask'],0)
        self.assertEqual(frame['stable_opposed'],0)
        self.assertIsNone(frame['index_friction_ratio'])
        self.assertEqual(summary['first_gap_300_800_ms'],400.)
        self.assertEqual(summary['index_loaded_fraction_300_800'],0.)


if __name__=='__main__':unittest.main()
