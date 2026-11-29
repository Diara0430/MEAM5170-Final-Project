"""Shorten only the index proximal goal; keep middle and ring nominal."""
from controllers.proximal_cushion import ProximalCushionClosure


class SelectiveIndexClosure(ProximalCushionClosure):
    def __init__(self,model,hand,*,scale=.75):
        if not 0.<scale<=1.:raise ValueError('scale must be in (0, 1]')
        # 基线几何追踪不变，只对食指近掌关节采用较短的目标。
        super().__init__(model,hand,scale=1.)
        self.index_goal[1]*=scale
