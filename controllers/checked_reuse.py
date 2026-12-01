"""Experimental checked OSQP update and discard-on-failure fallback.

Uses an undocumented OSQP 1.1.3 interface only in an isolated prototype.
It does not establish numerical equivalence or enable reuse in the live planner.
"""
import numpy as np
import osqp
from controllers.qp import new_solver
from scipy import sparse
from controllers.rolling_reuse import ExperimentalRollingReuse, RollingWorkspace


class CheckedWorkspace(RollingWorkspace):
    def __init__(self, rho=.1):
        super().__init__(rho)
        self.fallbacks = 0
        self.last_fallback = None

    def _update_checked(self, P, q, A, l, u):
        # This private interface was checked on 1.1.3; use fresh setup on other versions.
        raw = self.solver._solver
        infinity = self.solver.constant('OSQP_INFTY')
        status = raw.update_data_vec(q=q, l=np.maximum(l, -infinity), u=np.minimum(u, infinity))
        if status != 0:
            raise RuntimeError(f'OSQP vector update failed: {status}')
        status = raw.update_data_mat(P_x=P.data, P_i=None, A_x=A.data, A_i=None)
        if status != 0:
            raise RuntimeError(f'OSQP matrix update failed: {status}')

    def setup(self, P, q, A, l, u, **options):
        P = sparse.triu(P, format='csc') if sparse.tril(P, -1).data.size else P.tocsc(copy=True)
        A = A.tocsc(copy=True); P.sort_indices(); A.sort_indices()
        q = np.asarray(q, dtype=float); l = np.asarray(l, dtype=float); u = np.asarray(u, dtype=float)
        options = dict(options); options.setdefault('rho', self.rho)
        if (not np.isfinite(np.r_[P.data, A.data, q]).all() or np.isnan(l).any() or np.isnan(u).any()
                or np.any(l > u)):
            self.clear()
            raise ValueError('Invalid QP data')
        key = (P.shape, P.indptr.tobytes(), P.indices.tobytes(), A.shape, A.indptr.tobytes(),
               A.indices.tobytes(), tuple(sorted(options.items())))
        if self.key == key:
            try:
                if osqp.__version__ != '1.1.3':
                    raise RuntimeError('Unvalidated OSQP version; fresh setup required')
                self._update_checked(P, q, A, l, u)
                self.solver.update_settings(rho=float(options['rho']))
                warm_status = self.solver.warm_start(x=np.zeros(P.shape[0]), y=np.zeros(A.shape[0]))
                if warm_status != 0:
                    raise RuntimeError(f'OSQP warm start failed: {warm_status}')
                self.hits += 1
                return self.solver
            except Exception as exc:
                # A failed update can mutate the old solver. Never solve with it again.
                self.fallbacks += 1
                self.last_fallback = f'{type(exc).__name__}: {exc}'
                self.clear()
        # If setup itself fails, keep no old solver to accidentally reuse.
        self.clear()
        solver = new_solver()
        solver.setup(P=P, q=q, A=A, l=l, u=u, **options)
        self.solver = solver; self.key = key; self.misses += 1
        return solver


class ExperimentalCheckedReuse(ExperimentalRollingReuse):
    """Isolated diagnostic planner; default MPC never instantiates this class."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.workspace = CheckedWorkspace()
