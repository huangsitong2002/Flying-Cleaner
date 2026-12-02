"""剩余问题的价值上界：按时间和按水量各做一次分数背包，取较小者。"""
from ..geometry import euclid
from ..plan import metric_for, row_neighbours


def _frac_knapsack(items, budget):
    if budget <= 0:
        return 0.0
    tot = 0.0
    left = budget
    for val, wt in sorted(items, key=lambda x: -x[0] / max(x[1], 1e-9)):
        if wt <= left:
            tot += val
            left -= wt
        else:
            tot += val * left / wt
            break
    return tot


def knapsack_ub(inst, cs, state, available, metric=None):
    metric = metric or metric_for(inst, cs)
    p = inst.params
    v = p["v"]
    dP, s, w = inst.dP, inst.s, inst.w
    ids = [i for i in available if i not in cs.forbidden and i not in state.served and dP[i] > 0]
    if not ids:
        return 0.0
    time_left = cs.T_end - state.t
    water_left = cs.W_day - state.day_water
    nbrs = row_neighbours(inst)
    L = float(p["unit_len"])
    tau0 = float(p["tau_0"])
    id_set = set(ids) | ({state.cur} if state.cur else set())
    nodes = [0] + ids + ([state.cur] if state.cur and state.cur not in ids else [])
    W_max, T_refill = float(p["W_max"]), float(p["T_refill"])
    R = max(0.0, W_max - state.trip_water) if state.in_trip else 0.0
    r_min = min(max(0.0, euclid(inst.coords[i], inst.coords[0]) - 0.5 * L) for i in ids) / v
    c = T_refill + r_min
    per_litre = c / W_max
    delta = T_refill if (not state.in_trip and (state.trips_started == 0 or state.ready)) else 0.0
    time_left += R * per_litre + delta
    water_left = min(water_left, R + max(0, cs.K_max - state.trips_started) * W_max)
    if state.cur:
        time_left += tau0
    items_t, items_w = [], []
    for i in ids:
        deg = len(nbrs.get(i, set()) & id_set)
        if deg:
            wt = s[i] - tau0
            wt += tau0 * max(0.0, 1.0 - 0.5 * deg)
        else:
            wt = s[i]
            dnn = min(metric.dist(i, j) for j in nodes if j != i)
            wt += max(0.0, dnn - L) / v
        wt += w[i] * per_litre
        val = dP[i] * cs.weight(i)
        items_t.append((val, wt))
        items_w.append((val, w[i]))
    return min(_frac_knapsack(items_t, time_left), _frac_knapsack(items_w, water_left))
