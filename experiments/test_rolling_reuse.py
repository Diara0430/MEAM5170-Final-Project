"""Checks for the experimental, opt-in solver workspace."""
import unittest
import numpy as np
import osqp
from scipy import sparse
from controllers.rolling_reuse import RollingWorkspace


class WorkspaceTests(unittest.TestCase):
    def test_updates_and_structure_change(self):
        workspace = RollingWorkspace()
        eye = sparse.eye(2, format='csc')
        q = np.array([-1., -2.]); lower = np.array([-3., -3.]); upper = -lower
        options = dict(verbose=False, polishing=False, eps_abs=1e-7, eps_rel=1e-7)
        first = workspace.setup(eye, q, eye, lower, upper, **options).solve()
        p2 = sparse.diags([2., 3.], format='csc')
        actual = workspace.setup(p2, q, eye, lower, upper, **options).solve()
        reference = osqp.OSQP(); reference.setup(P=p2, q=q, A=eye, l=lower, u=upper, **options)
        expected = reference.solve()
        self.assertEqual(first.info.status_val, 1)
        self.assertEqual(actual.info.status_val, 1)
        np.testing.assert_allclose(actual.x, expected.x, atol=1e-5, rtol=0)
        self.assertEqual((workspace.hits, workspace.misses), (1, 1))
        changed = sparse.csc_matrix([[1., 1.], [0., 1.]])
        workspace.setup(p2, q, changed, lower, upper, **options)
        self.assertEqual(workspace.misses, 2)
        workspace.clear()
        self.assertIsNone(workspace.solver)
        self.assertIsNone(workspace.key)

    def test_invalid_bounds_rejected(self):
        workspace = RollingWorkspace(); eye = sparse.eye(2, format='csc')
        with self.assertRaises(ValueError):
            workspace.setup(eye, np.zeros(2), eye, np.ones(2), np.zeros(2), verbose=False)


if __name__ == '__main__': unittest.main()
