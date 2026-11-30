"""Validate impulse decomposition in analytic free flight and simulated contact."""
import unittest
import mujoco
import numpy as np
from experiments.object_impulse_audit import ObjectImpulseAudit


XML='''<mujoco><option timestep="0.002" integrator="implicitfast" gravity="0 0 -9.81"/>
<worldbody><geom name="floor" type="plane" size="1 1 .1"/>
<body name="projectile" pos="0 0 0.3"><freejoint name="flight"/>
<geom name="projectile" type="box" size=".02 .03 .04" mass=".06"/></body></worldbody></mujoco>'''


class ObjectImpulseTests(unittest.TestCase):
    def setup_model(self):
        m=mujoco.MjModel.from_xml_string(XML);d=mujoco.MjData(m);mujoco.mj_forward(m,d)
        return m,d,ObjectImpulseAudit(m)

    def test_free_fall_and_principal_axis_spin(self):
        m,d,a=self.setup_model();d.joint('flight').qvel[:]=[1.,0.,0.,5.,0.,0.];mujoco.mj_forward(m,d)
        previous=d.qvel.copy();t=d.time;mujoco.mj_step(m,d);a.record(m,d,t,0.,previous)
        row=a.rows[-1];self.assertEqual(row['contact_count'],0)
        self.assertLess(row['linear_residual_Ns'],1e-10)
        self.assertLess(row['angular_residual_Nms'],1e-10)
        self.assertAlmostEqual(row['gravity_impulse_Ns'],.06*9.81*.002)

    def test_ground_contact_impulse_sign(self):
        m,d,a=self.setup_model();d.joint('flight').qpos[2]=.041;d.joint('flight').qvel[2]=-1.
        mujoco.mj_forward(m,d);observed=[]
        for _ in range(20):
            previous=d.qvel.copy();t=d.time;mujoco.mj_step(m,d);a.record(m,d,t,0.,previous)
            row=a.rows[-1]
            if row['contact_count']:
                observed.append(row)
        self.assertTrue(observed)
        self.assertGreater(max(x['floor_force_N'] for x in observed),0.)
        self.assertLess(max(x['linear_residual_Ns'] for x in observed),1e-8)
        self.assertLess(max(x['contact_vs_constraint_force_N'] for x in observed),1e-7)
        self.assertLess(max(x['contact_vs_constraint_torque_Nm'] for x in observed),1e-7)

    def test_external_force_is_included(self):
        m,d,a=self.setup_model();d.xfrc_applied[m.body('projectile').id,:3]=[.4,-.2,.8]
        previous=d.qvel.copy();t=d.time;mujoco.mj_step(m,d);a.record(m,d,t,0.,previous)
        self.assertLess(a.rows[-1]['linear_residual_Ns'],1e-10)

    def test_rotated_box_contact_torque_frame(self):
        m,d,a=self.setup_model();d.joint('flight').qpos[2]=.037
        quat=np.array([.97,.10,.15,.16]);d.joint('flight').qpos[3:]=quat/np.linalg.norm(quat)
        d.joint('flight').qvel[:]=[.1,0.,-.5,4.,5.,6.];mujoco.mj_forward(m,d)
        for _ in range(15):
            previous=d.qvel.copy();t=d.time;mujoco.mj_step(m,d);a.record(m,d,t,0.,previous)
        observed=[x for x in a.rows if x['contact_count']]
        self.assertTrue(observed)
        self.assertGreater(max(x['contact_torque_Nm'] for x in observed),1e-4)
        self.assertLess(max(x['contact_vs_constraint_torque_Nm'] for x in observed),1e-7)

    def test_offset_center_of_mass_is_rejected(self):
        xml=XML.replace('<freejoint name="flight"/>','<freejoint name="flight"/><inertial pos=".01 0 0" mass=".06" diaginertia=".0001 .0001 .0001"/>')
        m=mujoco.MjModel.from_xml_string(xml)
        with self.assertRaises(ValueError):ObjectImpulseAudit(m)

    def test_free_asymmetric_rotation_residual_decreases_with_timestep(self):
        residuals=[]
        for dt in (.002,.001):
            m=mujoco.MjModel.from_xml_string(XML.replace('0.002',str(dt)))
            d=mujoco.MjData(m);d.joint('flight').qvel[3:]=[4.,5.,6.];mujoco.mj_forward(m,d)
            audit=ObjectImpulseAudit(m);previous=d.qvel.copy();mujoco.mj_step(m,d)
            audit.record(m,d,0.,0.,previous);residuals.append(audit.rows[-1]['angular_residual_Nms'])
        self.assertGreater(residuals[0],0.)
        self.assertLess(residuals[1],.4*residuals[0])


if __name__=='__main__':unittest.main()
