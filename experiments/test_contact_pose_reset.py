"""Check reset readiness and ensure pre-contact velocity cannot enter the fit."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from controllers.contact_pose_reset import contact_reset_prediction


class ContactResetTest(unittest.TestCase):
    def test_fallback_until_three_delivered_post_contact_frames(self):
        rot=Rotation.identity()
        positions=[(0.,np.array([-5.,0.,0.])),(.02,np.array([1.,0.,0.])),(.04,np.array([2.,0.,0.]))]
        rotations=[(t,rot) for t,_ in positions]
        p,r,ready=contact_reset_prediction(positions,rotations,0.,.1)
        self.assertFalse(ready)
        np.testing.assert_allclose(p,[2,0,0])
        np.testing.assert_allclose(r.as_matrix(),rot.as_matrix())

    def test_fit_ignores_precontact_history(self):
        times=[-.02,.02,.04,.06]
        positions=[(t,np.array([t,0.,0.])) for t in times]
        rotations=[(t,Rotation.from_euler('z',t)) for t in times]
        p,r,ready=contact_reset_prediction(positions,rotations,0.,.1)
        self.assertTrue(ready)
        np.testing.assert_allclose(p,[.1,0.,0.],atol=1e-12)
        self.assertAlmostEqual(r.as_euler('xyz')[2],.1,places=10)
        positions[0]=(-.02,np.array([999.,0.,0.]))
        rotations[0]=(-.02,Rotation.from_euler('x',2.))
        p2,r2,ready2=contact_reset_prediction(positions,rotations,0.,.1)
        self.assertTrue(ready2)
        np.testing.assert_allclose(p2,p,atol=1e-12)
        np.testing.assert_allclose(r2.as_matrix(),r.as_matrix(),atol=1e-12)


if __name__=='__main__':unittest.main()
