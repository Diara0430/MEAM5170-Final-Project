"""Optional LEAP finger actuator and contact stiffness settings (needs MuJoCo)."""
import unittest

import numpy as np

from scene_setup.finger_model import FINGERTIPS, PALM, hand_actuators, set_contact_timeconst, set_finger_actuators, set_hand_padding
from scene_setup.scene import build_scene


class FingerModelTest(unittest.TestCase):
    def test_torque_limit_and_gain(self):
        model = build_scene("box")
        ids = hand_actuators(model)
        self.assertEqual(len(ids), 16)
        kv = -model.actuator_biasprm[ids, 2].copy()
        set_finger_actuators(model, torque=.95, kp=5.)
        self.assertTrue(np.all(model.actuator_forcelimited[ids] == 1))
        np.testing.assert_allclose(model.actuator_forcerange[ids], [[-.95, .95]] * 16)
        np.testing.assert_allclose(model.actuator_gainprm[ids, 0], 5.)
        np.testing.assert_allclose(model.actuator_biasprm[ids, 1], -5.)
        np.testing.assert_allclose(-model.actuator_biasprm[ids, 2], kv * np.sqrt(5. / 20.))
        arm = [model.actuator(f"act{i}").id for i in range(1, 8)]
        self.assertTrue(np.all(model.actuator_gainprm[arm, 0] > 20.))     # arm untouched

    def test_contact_timeconst(self):
        model = build_scene("box")
        floor = model.geom("floor").id
        before = model.geom_solref[floor].copy()
        set_contact_timeconst(model, .004)
        self.assertEqual(model.geom_solref[model.geom("projectile").id, 0], .004)
        hand = [g for g in range(model.ngeom) if model.body(model.geom_bodyid[g]).name.startswith("hand/")]
        self.assertTrue(np.all(model.geom_solref[hand, 0] == .004))
        np.testing.assert_allclose(model.geom_solref[floor], before)

    def test_padding(self):
        model = set_hand_padding(build_scene("box"), PALM + FINGERTIPS, pad_timeconst=.01)
        for g in range(model.ngeom):
            name = model.body(model.geom_bodyid[g]).name
            if name.startswith("hand/"):
                self.assertEqual(model.geom_solref[g, 0], .01 if name in PALM + FINGERTIPS else .004)
        self.assertLess(model.geom_solmix[model.geom("projectile").id], 1e-5)
        with self.assertRaises(ValueError):
            set_hand_padding(build_scene("box"), ("hand/nope",))

    def test_invalid(self):
        model = build_scene("box")
        with self.assertRaises(ValueError):
            set_contact_timeconst(model, .003)                # below 2 * timestep
        for kwargs in (dict(torque=0.), dict(kp=-1.), dict(torque=np.nan)):
            with self.assertRaises(ValueError):
                set_finger_actuators(model, **kwargs)


if __name__ == "__main__":
    unittest.main()
