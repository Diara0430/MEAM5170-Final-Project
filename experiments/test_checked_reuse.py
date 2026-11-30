"""Failure-path tests for the isolated checked OSQP workspace."""
import unittest
from unittest.mock import patch
import numpy as np
import osqp
from scipy import sparse
from controllers.checked_reuse import CheckedWorkspace


class CheckedWorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.w = CheckedWorkspace()
        self.P = sparse.eye(2, format='csc'); self.A = sparse.eye(2, format='csc')
        self.q = np.array([-1., -2.]); self.lower = np.full(2, -3.); self.upper = -self.lower
        self.opt = dict(verbose=False, polishing=False, eps_abs=1e-7, eps_rel=1e-7)

    def setup_solver(self, q=None):
        return self.w.setup(self.P, self.q if q is None else q, self.A, self.lower, self.upper, **self.opt)

    def test_successful_update_and_solution(self):
        previous = self.setup_solver()
        current = self.setup_solver(np.array([-2., -1.]))
        self.assertIs(previous, current)
        np.testing.assert_allclose(current.solve().x, [2., 1.], atol=1e-5, rtol=0)
        self.assertEqual((self.w.hits, self.w.fallbacks), (1, 0))

    def test_failure_after_partial_mutation_discards_workspace(self):
        previous = self.setup_solver()
        def corrupt_then_fail(P, q, A, l, u):
            previous._solver.update_data_vec(q=np.array([100., 100.]), l=None, u=None)
            raise RuntimeError('injected failure after mutation')
        with patch.object(self.w, '_update_checked', side_effect=corrupt_then_fail):
            current = self.setup_solver(np.array([-2., -1.]))
        self.assertIsNot(current, previous)
        np.testing.assert_allclose(current.solve().x, [2., 1.], atol=1e-5, rtol=0)
        self.assertEqual(self.w.fallbacks, 1)
        self.assertIn('injected failure', self.w.last_fallback)

    def test_failed_fresh_setup_cannot_expose_old_solver(self):
        self.setup_solver()
        bad_p = sparse.diags([-10., -10.], format='csc')
        with self.assertRaises(Exception):
            self.w.setup(bad_p, self.q, self.A, self.lower, self.upper, **self.opt)
        self.assertIsNone(self.w.solver)
        self.assertIsNone(self.w.key)

    def test_unrecognized_version_uses_fresh_solver(self):
        previous = self.setup_solver()
        with patch.object(osqp, '__version__', 'unvalidated'):
            current = self.setup_solver()
        self.assertIsNot(previous, current)
        self.assertEqual(self.w.fallbacks, 1)
        self.assertEqual(current.solve().info.status_val, 1)

    def test_invalid_bounds_clear_old_solver(self):
        self.setup_solver()
        with self.assertRaises(ValueError):
            self.w.setup(self.P, self.q, self.A, np.array([np.nan, 0.]), self.upper, **self.opt)
        self.assertIsNone(self.w.solver)


if __name__ == '__main__': unittest.main()
