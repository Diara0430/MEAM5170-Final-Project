import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from controllers.cart_deadline_stop import stopping_curve
from experiments.mobile_base_integration import GuardedRequestBase, RequestBase
from meam517_catching import parser_for,config

class TestCartDeadlineStop(unittest.TestCase):
    def test_stopping_curve_and_infeasible_deadline(self):
        bounds=np.array([[-1.,1.],[-1.,1.]])
        c=stopping_curve([0.,0.],[.3,0.],1.,1.5,bounds,1.65,6.2)
        self.assertIsNotNone(c);np.testing.assert_allclose(c(1.),[0.,0.],atol=1e-9)
        np.testing.assert_allclose(c.derivative()(1.),[.3,0.],atol=1e-9)
        np.testing.assert_allclose(c.derivative()(c.x[-1]),[0.,0.],atol=1e-9)
        self.assertLessEqual(c.x[-1],1.5)
        self.assertIsNone(stopping_curve([0.,0.],[1.,0.],1.,1.001,bounds,1.65,6.2))
    def test_guard_is_opt_in(self):
        args=parser_for(config()).parse_args(['mobile']);self.assertFalse(args.base_deadline_guard)
        args=parser_for(config()).parse_args(['mobile','--base-request','--base-deadline-guard']);self.assertTrue(args.base_deadline_guard)
    def setup_base(self,speed,crossing):
        base=object.__new__(GuardedRequestBase);base.abort_catch=False;base.guard_events=[];base.guard_samples=[];base._guard_estimate=None
        base.standby=np.array([0.,0.,.8]);base.settle_lead=.15;base.qadr=[0,1];base.dofs=[0,1]
        base.bounds=np.array([[-1.,1.],[-1.,1.]]);base.speed_limit=1.65;base.accel_limit=6.2
        base.curve=SimpleNamespace(x=[0.,2.]);base.goal=np.array([.5,0.])
        data=SimpleNamespace(qpos=np.array([0.,0.]),qvel=np.array([speed,0.]))
        estimate=SimpleNamespace(descending_crossing=lambda h:crossing)
        with patch.object(RequestBase,'command',return_value=None):base.command(data,1.,estimate)
        return base
    def test_guard_aborts_and_replaces_late_curve(self):
        base=self.setup_base(.3,1.5);self.assertTrue(base.abort_catch);self.assertEqual(base.guard_events[0]['reference_feasible'],1)
        self.assertLessEqual(base.curve.x[-1],1.35);self.assertEqual(len(base.guard_samples),1)
    def test_infeasible_reference_uses_hold_and_aborts(self):
        base=self.setup_base(.8,1.16);self.assertTrue(base.abort_catch);self.assertIsNone(base.curve)
        self.assertEqual(base.guard_events[0]['reference_feasible'],0)
if __name__=='__main__':unittest.main()
