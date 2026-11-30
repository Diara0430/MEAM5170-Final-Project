"""Validate signed distances, clipping and sampled loss event semantics."""
import unittest
import mujoco
from experiments.collision_gap_audit import closest_group, GapAudit
from scene_setup.scene import build_scene
import numpy as np
from experiments.analyze_collision_gap import event


class CollisionGapTests(unittest.TestCase):
    def test_sphere_distances_and_censoring(self):
        xml='''<mujoco><worldbody><geom name="a" type="sphere" size="0.01" pos="0 0 0"/>
        <geom name="b" type="sphere" size="0.01" pos="0.05 0 0"/></worldbody></mujoco>'''
        model=mujoco.MjModel.from_xml_string(xml);data=mujoco.MjData(model);mujoco.mj_forward(model,data)
        a=model.geom('a').id;b=model.geom('b').id
        distance,geom,censored=closest_group(model,data,b,[a],.1)
        self.assertAlmostEqual(distance,.03,places=8)
        self.assertEqual(geom,a);self.assertFalse(censored)
        distance,geom,censored=closest_group(model,data,b,[a],.02)
        self.assertAlmostEqual(distance,.02);self.assertIsNone(geom);self.assertTrue(censored)

    def test_observation_duration_and_live_state(self):
        model=build_scene('box');data=mujoco.MjData(model);mujoco.mj_forward(model,data)
        audit=GapAudit(model)
        before=np.concatenate((data.qpos.copy(),data.qvel.copy(),data.ctrl.copy()))
        audit.observe(model,data,1.,0.,0.,data.qvel.copy(),None)
        self.assertEqual(len(audit.gaps),0)
        audit.max_duration_s=2.3
        audit.observe(model,data,1.,0.,0.,data.qvel.copy(),None)
        self.assertEqual(audit.gaps[0]['ms'],1000.)
        np.testing.assert_array_equal(before,np.concatenate((data.qpos,data.qvel,data.ctrl)))

    def test_loss_is_sampled_and_floor_censored(self):
        def gap(t,mask):
            out={'ms':str(t),'loaded_mask':str(mask)}
            for n in ('index','middle','ring','thumb','palm'):
                out[n+'_distance_mm']='1';out[n+'_censored']='0'
            return out
        gaps=[gap(40,0),gap(50,2),gap(60,0),gap(70,16),gap(80,0)]
        digits=[{'ms':'76','floor':'1'}]
        result=event(gaps,digits)
        self.assertEqual(result['first_no_load_step_start_ms'],60.)
        self.assertEqual(result['next_loaded_step_start_ms'],70.)
        self.assertEqual(result['observation_end_step_start_ms'],70.)
        self.assertEqual(result['middle_distance_mm'],1.)


if __name__=='__main__':unittest.main()
