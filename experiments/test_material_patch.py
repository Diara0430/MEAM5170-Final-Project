import unittest
import numpy as np
from experiments.material_patch_audit import associate, tangent_anchor_separation


def point(geom, obj, hand):
    return dict(geom=geom,object_local=np.array(obj,dtype=float),hand_local=np.array(hand,dtype=float))


class MaterialPatchTests(unittest.TestCase):
    def test_matching_is_one_to_one_and_uses_both_bodies(self):
        old=[point(1,[0,0,0],[0,0,0])]
        new=[point(1,[.001,0,0],[.001,0,0]),point(1,[.0015,0,0],[.0015,0,0]),
             point(1,[.001,0,0],[.003,0,0]),point(2,[0,0,0],[0,0,0])]
        self.assertEqual(associate(old,new),{0:0})

    def test_known_tangent_and_normal_motion(self):
        I=np.eye(3);zero=np.zeros(3);normal=np.array([0.,0.,1.])
        self.assertAlmostEqual(tangent_anchor_separation(np.array([.003,.004,.1]),I,zero,I,zero,zero,normal),.005)
        self.assertAlmostEqual(tangent_anchor_separation(zero,I,zero,I,zero,zero,normal),0.)


if __name__=='__main__':
    unittest.main()
