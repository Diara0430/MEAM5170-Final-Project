import tempfile
import unittest
from pathlib import Path
import numpy as np
from experiments.analyze_contact_solver_sensitivity import compare_state

class ContactSolverSensitivityTests(unittest.TestCase):
    def test_equal_and_different_numeric_states(self):
        with tempfile.TemporaryDirectory() as d:
            a=Path(d)/'a.npz';b=Path(d)/'b.npz'
            np.savez(a,qpos=[1.,2.],time=1.);np.savez(b,qpos=[1.,2.],time=1.)
            self.assertEqual(compare_state(a,b),0.)
            np.savez(b,qpos=[1.,2.25],time=1.)
            self.assertAlmostEqual(compare_state(a,b),.25)

    def test_nonfinite_state_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            a=Path(d)/'a.npz';b=Path(d)/'b.npz'
            np.savez(a,qpos=[1.]);np.savez(b,qpos=[np.nan])
            with self.assertRaises(ValueError):compare_state(a,b)

    def test_different_snapshot_fields_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            a=Path(d)/'a.npz';b=Path(d)/'b.npz'
            np.savez(a,qpos=[1.]);np.savez(b,qvel=[1.])
            with self.assertRaises(ValueError):compare_state(a,b)

if __name__=='__main__':unittest.main()
