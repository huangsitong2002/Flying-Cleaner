"""认证间隙：修复后计划的价值与剩余问题上界的相对差距，用来决定是否精修。"""
from ..solvers.bounds import knapsack_ub


def plan_value(plan, inst, cs):
    dP = inst.dP
    return sum(dP[i] * cs.weight(i) for t in plan.trips for i in t)


def certified_gap(plan, inst, cs, state, available, metric=None, info=None):
    ub = knapsack_ub(inst, cs, state, available, metric=metric)
    v = plan_value(plan, inst, cs)
    if info is not None:
        info["ub"] = round(ub, 3)
    if ub <= 1e-9:
        return 0.0
    return max(0.0, 1.0 - v / ub)
