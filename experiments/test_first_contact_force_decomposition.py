import unittest
import mujoco
import numpy as np
from experiments.first_contact_force_decomposition import contact_terms


class ForceDecompositionTests(unittest.TestCase):
    def test_isolates_sphere_hand_contact_constraint(self):
        model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <body name="hand/palm_lower"><geom type="plane" size="1 1 .1"/></body>
          <body name="projectile" pos="0 0 .0249"><freejoint/>
          <geom name="projectile" type="sphere" size=".025" mass=".06"/></body>
          </worldbody></mujoco>''')
        data=mujoco.MjData(model);mujoco.mj_forward(model,data)
        force,contacts,nrows=contact_terms(model,data)
        self.assertGreater(len(contacts),0)
        self.assertGreater(nrows,0)
        self.assertGreater(contacts[0]['normal_N'],0)
        np.testing.assert_allclose(force,data.qfrc_constraint,rtol=1e-10,atol=1e-10)

    def test_no_contact_has_zero_contribution(self):
        model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <body name="hand/palm_lower"><geom type="plane" size="1 1 .1"/></body>
          <body name="projectile" pos="0 0 .1"><freejoint/>
          <geom name="projectile" type="sphere" size=".025" mass=".06"/></body>
          </worldbody></mujoco>''')
        data=mujoco.MjData(model);mujoco.mj_forward(model,data)
        force,contacts,nrows=contact_terms(model,data)
        self.assertEqual(contacts,[]);self.assertEqual(nrows,0)
        np.testing.assert_array_equal(force,np.zeros(model.nv))


if __name__=='__main__':unittest.main()
