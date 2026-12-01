"""Contact-detection delay and tactile-free hand (needs MuJoCo)."""
import unittest

import mujoco
import numpy as np

from controllers.blind_hand import blind
from controllers.hand import LeapHand
from controllers.lead_closure import LeadClosure
from controllers.sphere_cage import SphereCageClosure
from experiments.intercept_tracking import initial
from experiments.mpc_ball_catch import run_case
from scene_setup.scene import build_scene


class TactileAblationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_scene("ball")
        cls.data = initial(cls.model)

    def test_delay_bounds(self):
        for delay in (-.001, .2, np.nan):
            with self.assertRaises(ValueError):
                run_case(self.model, np.zeros(3), np.zeros(3), 0, "long_arc", 0, "mpc_match",
                         contact_detection_delay=delay)

    def test_post_contact_object_options(self):
        with self.assertRaises(ValueError):
            run_case(self.model, np.zeros(3), np.zeros(3), 0, "long_arc", 0, "mpc_match",
                     post_contact_object="oracle")
        with self.assertRaises(ValueError):   # predictive needs a camera observer
            run_case(self.model, np.zeros(3), np.zeros(3), 0, "long_arc", 0, "mpc_match",
                     post_contact_object="predictive")

    def test_blind_hand_reads_nothing(self):
        for cls in (SphereCageClosure, LeadClosure):
            hand = blind(cls)(self.model, LeapHand(self.model))
            self.assertIsInstance(hand, cls)
            before = (hand.thumb_load, hand.loaded_time, hand.support_time, hand.loads.copy(), hand.support.holding)
            data = mujoco.MjData(self.model)
            mujoco.mj_copyData(data, self.model, self.data)
            hand.observe(self.model, data, velocity=data.qvel.copy())
            after = (hand.thumb_load, hand.loaded_time, hand.support_time, hand.loads, hand.support.holding)
            self.assertEqual(before[:3], after[:3])
            np.testing.assert_array_equal(before[3], after[3])
            self.assertEqual(before[4], after[4])


if __name__ == "__main__":
    unittest.main()
