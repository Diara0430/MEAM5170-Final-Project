"""Experimental smaller proximal finger goals for the existing LEAP closure."""
import copy
from controllers.sphere_cage import SphereCageClosure


class ProximalCushionClosure(SphereCageClosure):
    def __init__(self, model, hand, *, scale=.75):
        if not 0. < scale <= 1.:
            raise ValueError('scale must be in (0, 1]')
        # 只减少非拇指近掌关节的闭合参考；不改机器人模型或其他实验中的手形。
        modified = copy.copy(hand)
        modified.closed = hand.closed.copy()
        modified.closed[[5,9]] *= scale
        super().__init__(model, modified)
        # 食指 1 号由 SphereCage 独立轨迹覆盖，因此单独调整该参考终点。
        self.index_goal[1] *= scale
