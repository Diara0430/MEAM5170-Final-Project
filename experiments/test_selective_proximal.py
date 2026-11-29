"""Verify selective closure leaves support fingers and caller's hand unchanged."""
import unittest
import numpy as np
from controllers.hand import LeapHand
from controllers.selective_proximal import SelectiveIndexClosure
from scene_setup.scene import build_scene


class SelectiveProximalTest(unittest.TestCase):
    def test_index_only_is_shortened(self):
        model=build_scene('box');hand=LeapHand(model);original=hand.closed.copy()
        closure=SelectiveIndexClosure(model,hand,scale=.75)
        self.assertAlmostEqual(closure.index_goal[1],.6)
        np.testing.assert_array_equal(closure.hand.closed,original)
        np.testing.assert_array_equal(hand.closed,original)

    def test_scale_validation(self):
        model=build_scene('box');hand=LeapHand(model)
        for bad in (0.,-1.,1.1):
            with self.assertRaises(ValueError):SelectiveIndexClosure(model,hand,scale=bad)


if __name__=='__main__':unittest.main()
