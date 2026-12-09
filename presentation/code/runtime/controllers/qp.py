"""OSQP construction without the per-instance backend probe.

``osqp.OSQP()`` (OSQP >= 1.0) calls ``default_algebra()`` on every construction, which
tries to import the optional CUDA and MKL backends. Failed imports are not cached, so
each new solver searches ``sys.path`` on disk (about 1 ms on Windows). The catching MPC
builds several fresh solvers per 20 ms control period, so this alone could push solves
past the deadline. The backend is resolved once here, with the same rule as OSQP
(``OSQP_ALGEBRA_BACKEND`` first, then cuda, mkl, builtin), so the solver and its
results are unchanged.
"""
import osqp

try:
    from osqp.interface import default_algebra
except ImportError:  # OSQP < 1.0 has a single backend and no probe
    ALGEBRA = None
else:
    ALGEBRA = default_algebra()


def new_solver():
    return osqp.OSQP() if ALGEBRA is None else osqp.OSQP(algebra=ALGEBRA)
