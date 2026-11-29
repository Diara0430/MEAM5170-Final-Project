"""Ensure proximal reference reduction is isolated to the experimental controller."""
import unittest
import numpy as np
from controllers.hand import LeapHand
from controllers.proximal_cushion import ProximalCushionClosure
from scene_setup.scene import build_scene


class ProximalCushionTest(unittest.TestCase):
    def test_shorter_targets_without_mutating_caller_or_thumb(self):
        model=build_scene('box');hand=LeapHand(model);original=hand.closed.copy()
        closure=ProximalCushionClosure(model,hand,scale=.75)
        np.testing.assert_array_equal(hand.closed,original)
        np.testing.assert_allclose(closure.hand.closed[[5,9]],original[[5,9]]*.75)
        np.testing.assert_allclose(closure.hand.closed[12:],original[12:])
        self.assertAlmostEqual(closure.index_goal[1],.6)

    def test_invalid_scale(self):
        model=build_scene('box');hand=LeapHand(model)
        for value in (0.,-1.,1.1):
            with self.assertRaises(ValueError):ProximalCushionClosure(model,hand,scale=value)


if __name__=='__main__':unittest.main()
