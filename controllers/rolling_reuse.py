"""Experimental per-solve OSQP workspace reuse; never used by the default planner."""
import threading
import numpy as np
import osqp
from controllers.qp import new_solver
from scipy import sparse
from controllers.catching_mpc import CatchingMPC


class RollingWorkspace:
    """One owner's same-pattern candidate workspace, reset at each outer solve."""
    def __init__(self,rho=.1):
        if not np.isfinite(rho) or rho<=0:raise ValueError('Positive finite rho required')
        self.rho=float(rho);self.solver=None;self.key=None;self.hits=0;self.misses=0

    def clear(self):
        self.solver=None;self.key=None

    def setup(self,P,q,A,l,u,**options):
        # 与 OSQP 一致：二次矩阵只保存上三角，CSC 索引排序后再检查模式。
        P=sparse.triu(P,format='csc') if sparse.tril(P,-1).data.size else P.tocsc(copy=True)
        A=A.tocsc(copy=True);P.sort_indices();A.sort_indices()
        options=dict(options);options.setdefault('rho',self.rho)
        if not np.isfinite(np.r_[P.data,A.data,q]).all() or np.any(np.asarray(l)>np.asarray(u)):
            raise ValueError('Invalid QP data')
        key=(P.shape,P.indptr.tobytes(),P.indices.tobytes(),A.shape,A.indptr.tobytes(),A.indices.tobytes(),
             tuple(sorted(options.items())))
        if self.key==key:
            # 稀疏模式相同并不保证数值解等价；离线逐候选实验负责核查。
            self.solver.update(Px=P.data,Ax=A.data,q=q,l=l,u=u)
            self.solver.update_settings(rho=float(options['rho']))
            self.solver.warm_start(x=np.zeros(P.shape[0]),y=np.zeros(A.shape[0]))
            self.hits+=1
        else:
            solver=new_solver();solver.setup(P=P,q=q,A=A,l=l,u=u,**options)
            self.solver=solver;self.key=key;self.misses+=1
        return self.solver


class ExperimentalRollingReuse(CatchingMPC):
    """Explicit experimental planner; a workspace is confined to one solve call."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.workspace=RollingWorkspace();self._lock=threading.Lock()

    def _setup_qp_solver(self,P,q,A,l,u,**options):
        return self.workspace.setup(P,q,A,l,u,**options)

    def solve(self,*args,**kwargs):
        with self._lock:
            self.workspace.clear()
            try:return super().solve(*args,**kwargs)
            finally:self.workspace.clear()
