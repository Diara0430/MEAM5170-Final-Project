"""Focused checks for plan and matrix-pattern comparison in offline profiling."""
import unittest
import numpy as np
from controllers.catching_mpc import AccelerationReference
from experiments.rolling_pattern_probe import digest
from experiments.rolling_profile import plan_signature


class RollingProfileTest(unittest.TestCase):
    def test_digest_includes_shape_dtype_and_values(self):
        a=np.array([1,2,3,4],dtype=np.int32)
        self.assertEqual(digest(a),digest(a.copy()))
        self.assertNotEqual(digest(a),digest(a.reshape(2,2)))
        self.assertNotEqual(digest(a),digest(a.astype(np.float64)))
        b=a.copy();b[0]=5
        self.assertNotEqual(digest(a),digest(b))

    def test_plan_signature_sees_reference_changes(self):
        plan=AccelerationReference(0.,1.,np.zeros(3),np.eye(3),np.zeros(7),np.zeros(7),
                                   np.zeros(7),np.ones(7),.2,3.)
        original=plan_signature(plan)
        self.assertIsNone(plan_signature(None))
        plan.second[3]+=1.
        self.assertFalse(np.array_equal(original,plan_signature(plan)))


if __name__=='__main__':unittest.main()
