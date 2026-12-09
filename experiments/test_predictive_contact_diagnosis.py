import unittest
import numpy as np
from experiments.predictive_contact_diagnosis import Audit, error

class PredictionAuditTest(unittest.TestCase):
    def test_pose_error_and_quaternion_sign(self):
        a=np.array([0.,0.,0.,1.,0.,0.,0.]);b=a.copy();b[0]=.002;b[3:]*=-1
        pos,angle=error(a,b);self.assertAlmostEqual(pos,2.);self.assertAlmostEqual(angle,0.)
        self.assertEqual(error(None,b),(None,None))
    def test_timing_and_missing_prediction(self):
        a=Audit();p=np.array([0.,0.,0.,1.,0.,0.,0.])
        a(t=1.,predicted_onset=True,actual_onset=False,model_pose=p,actual_pose=p,first_step_peak_accel=3.)
        a(t=1.002,predicted_onset=False,actual_onset=True,model_pose=p,actual_pose=p,first_step_peak_accel=5.)
        self.assertAlmostEqual(a.summary()['prediction_minus_actual_ms'],-2.)
        self.assertEqual(a.summary()['first_contact_accel'],5.)
        self.assertIsNone(Audit().summary()['prediction_minus_actual_ms'])
if __name__=='__main__':unittest.main()
