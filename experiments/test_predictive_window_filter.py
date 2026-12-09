import unittest
from types import SimpleNamespace
from unittest.mock import patch
import mujoco
from controllers.deadline_arm_filter import DeadlineArmFilter
from controllers.predictive_window_filter import PredictiveWindowFilter, in_predicted_window
from scene_setup.scene import build_scene

class Estimate:
    def descending_crossing(self,height):return 1.

class PredictiveWindowTest(unittest.TestCase):
    def test_gate_is_causal_and_bounded(self):
        self.assertFalse(in_predicted_window(None,0,1.))
        self.assertTrue(in_predicted_window(Estimate(),0,.98))
        self.assertTrue(in_predicted_window(Estimate(),0,1.02))
        self.assertFalse(in_predicted_window(Estimate(),0,1.021))
    def test_config_is_restored_even_on_error(self):
        m=build_scene('box');d=mujoco.MjData(m);mujoco.mj_forward(m,d)
        tracker=PredictiveWindowFilter(m,SimpleNamespace(estimate=Estimate()),False,fast=True)
        nominal=tracker.config
        def fail(controller,data,plan,t):
            self.assertEqual(controller.config.acceleration,2.5)
            raise RuntimeError('test')
        with patch.object(DeadlineArmFilter,'apply_filter',fail):
            with self.assertRaises(RuntimeError):tracker.apply_filter(d,None,1.)
        self.assertIs(tracker.config,nominal)
        self.assertEqual(tracker.window_steps,1)
if __name__=='__main__':unittest.main()
