import unittest
import numpy as np
from experiments.contact_association_sensitivity import optimal_associate
from experiments.material_patch_audit import associate


def point(x, geom=1):
    v = np.array([x, 0., 0.])
    return dict(geom=geom, object_local=v, hand_local=v.copy())


class AssociationTests(unittest.TestCase):
    def test_maximum_cardinality_before_distance(self):
        old = [point(0), point(.0015)]
        new = [point(.0007), point(-.001)]
        self.assertEqual(len(associate(old, new)), 1)
        self.assertEqual(optimal_associate(old, new), {0: 1, 1: 0})

    def test_excludes_wrong_geometry_and_empty_input(self):
        self.assertEqual(optimal_associate([point(0, 1)], [point(0, 2)]), {})
        self.assertEqual(optimal_associate([], [point(0)]), {})
        self.assertEqual(optimal_associate([point(0)], []), {})

    def test_minimizes_cost_when_cardinality_is_equal(self):
        self.assertEqual(optimal_associate([point(0), point(.0015)],
                                           [point(.0014), point(.0001)]), {0: 1, 1: 0})


if __name__ == '__main__':
    unittest.main()
