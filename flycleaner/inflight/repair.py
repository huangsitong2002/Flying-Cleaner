"""拼接修复：毫秒级把剩余计划改成满足新约束的可行计划。"""
import time

from ..plan import metric_for, continuation_bonus, order_trips
from ..solvers.greedy import PlanBuilder

EPS = 1e-9
REFILL_POOL_CAP = 60


def _density(b, k, idx, dP, s, cs):
    ids = b.trips[k]
    i = ids[idx]
    prev = ids[idx - 1] if idx > 0 else b.starts[k]
    nxt = ids[idx + 1] if idx < len(ids) - 1 else 0
    m = b.metric
    marg = (m.dist(prev, i) + m.dist(i, nxt) - m.dist(prev, nxt)) / b.v + s[i] - continuation_bonus(b.inst, prev, i, nxt)
    return dP[i] * cs.weight(i) / max(marg, 1.0)


def _evict_cheapest(b, cs, dP, s, scope, allow_mandatory=False):
    worst = None
    for k in scope:
        for idx in range(len(b.trips[k])):
            if b.trips[k][idx] in cs.mandatory and not allow_mandatory:
                continue
            den = _density(b, k, idx, dP, s, cs)
            if worst is None or den < worst[0]:
                worst = (den, k, idx)
    if worst is None:
        return None
    return b.trips[worst[1]].pop(worst[2])


def _trip_ok(b, k):
    air, wat, _ = b.trip_air_water(k)
    return air <= b.B_max + EPS and wat <= b.W_max + EPS


def _global_ok(b):
    return b.total_time() <= b.time_left + EPS and b.total_water() <= b.water_left + EPS


def _clone(b):
    c = PlanBuilder(b.inst, b.cs, b.state, b.metric)
    c.trips = [list(t) for t in b.trips]
    c.starts, c.offsets, c.refill = list(b.starts), list(b.offsets), list(b.refill)
    c.start_ends = list(b.start_ends)
    c._cache = b._cache
    c.new_trips_left = b.new_trips_left
    return c


def _drop_trip(b, kk):
    dropped = b.trips[kk]
    del b.trips[kk]; del b.starts[kk]; del b.start_ends[kk]; del b.offsets[kk]; del b.refill[kk]
    b.new_trips_left += 1
    return dropped


def _restore_global(b, cs, dP, s, state, mode):
    evicted = []
    while True:
        n_new = len(b.trips) - (1 if state.in_trip else 0)
        if n_new > cs.K_max - state.trips_started:
            droppable = list(range(1 if state.in_trip else 0, len(b.trips)))
            if not droppable:
                break
            kk = min(droppable, key=lambda k: sum(dP[i] * cs.weight(i) for i in b.trips[k] if i not in cs.mandatory))
            evicted += _drop_trip(b, kk)
            continue
        if _global_ok(b):
            break
        if mode == "trip_drop" and len(b.trips) > (1 if state.in_trip else 0):
            cands = [k for k in range((1 if state.in_trip else 0), len(b.trips))
                     if not any(i in cs.mandatory for i in b.trips[k])]
            if cands:
                kk = min(cands, key=lambda k: sum(dP[i] * cs.weight(i) for i in b.trips[k]))
                evicted += _drop_trip(b, kk)
                continue
        ev = _evict_cheapest(b, cs, dP, s, range(len(b.trips)))
        if ev is None:
            ev = _evict_cheapest(b, cs, dP, s, range(len(b.trips)), allow_mandatory=True)
            if ev is None:
                break
        evicted.append(ev)
    _compact(b, state)
    return evicted


def _value(b, dP, cs):
    return sum(dP[i] * cs.weight(i) for t in b.trips for i in t)


def splice_repair(plan, inst, cs, state, available, metric=None):
    t0 = time.perf_counter()
    metric = metric or metric_for(inst, cs)
    dP, s, w = inst.dP, inst.s, inst.w
    b = PlanBuilder(inst, cs, state, metric)
    trips_in = [list(t) for t in plan.trips]
    if plan.continues:
        b.trips[0] = [i for i in trips_in[0] if i not in cs.forbidden and i not in state.served]
        rest = trips_in[1:]
    else:
        rest = trips_in
    for t in rest:
        t = [i for i in t if i not in cs.forbidden and i not in state.served]
        if not t or not b.can_open_trip():
            continue
        b.open_trip()
        b.trips[-1] = t
    dropped_forbidden = sum(len(t) for t in trips_in) - sum(len(t) for t in b.trips)
    evicted = []

    unmet = []
    in_plan = set(i for t in b.trips for i in t)
    for i in sorted((j for j in cs.mandatory if j not in in_plan and j not in state.served
                     and j not in cs.forbidden), key=lambda j: -dP[j]):
        placed = False
        for _attempt in range(12):
            best = None
            for k in range(len(b.trips)):
                for pos in range(len(b.trips[k]) + 1):
                    cand = b.trips[k][:pos] + [i] + b.trips[k][pos:]
                    if b.insertion_ok(k, cand, w[i]):
                        dt = b.total_time(k, cand) - b.total_time()
                        if best is None or dt < best[0]:
                            best = (dt, k, pos)
                if best is not None:
                    break
            if best is None and b.can_open_trip():
                b.open_trip()
                k = len(b.trips) - 1
                if b.insertion_ok(k, [i], w[i]):
                    best = (0.0, k, 0)
                else:
                    b.close_last_trip()
            if best is not None:
                b.trips[best[1]].insert(best[2], i)
                placed = True
                break
            ev = _evict_cheapest(b, cs, dP, s, range(len(b.trips)))
            if ev is None:
                break
            evicted.append(ev)
        if not placed:
            unmet.append(i)

    for k in range(len(b.trips)):
        while b.trips[k] and not _trip_ok(b, k):
            ev = _evict_cheapest(b, cs, dP, s, [k])
            if ev is None:
                ev = _evict_cheapest(b, cs, dP, s, [k], allow_mandatory=True)
                if ev is None:
                    break
            evicted.append(ev)

    best_b, best_key, best_ev, best_added = None, None, [], 0
    for mode in ("evict", "trip_drop"):
        bb = _clone(b)
        ev = _restore_global(bb, cs, dP, s, state, mode)
        added = _refill(bb, cs, dP, s, w, metric, available, state, set(evicted) | set(ev))
        val = _value(bb, dP, cs)
        hosted = set(i for t in bb.trips for i in t)
        n_unmet = sum(1 for i in cs.mandatory if i not in hosted and i not in state.served and i not in cs.forbidden)
        key = (-n_unmet, val)
        if best_key is None or key > (best_key[0], best_key[1] + 1e-9):
            best_b, best_key, best_ev, best_added = bb, key, ev, added
    b = best_b
    evicted += best_ev
    added = best_added
    out = order_trips(b.to_plan(), inst, cs, metric)
    hosted = set(out.panels())
    unmet = sorted(i for i in cs.mandatory if i not in hosted and i not in state.served and i not in cs.forbidden)
    ms = (time.perf_counter() - t0) * 1000.0
    return out, {"wall_ms": round(ms, 3), "dropped_forbidden": dropped_forbidden, "evicted": len(evicted),
                 "added": added, "mandatory_unmet": unmet}


def _refill(b, cs, dP, s, w, metric, available, state, extra_pool):
    in_plan = set(i for t in b.trips for i in t)
    pool = {i for i in available if i not in cs.forbidden and i not in state.served
            and i not in in_plan and dP[i] > 0}
    pool |= set(extra_pool) - in_plan - state.served
    if len(pool) > REFILL_POOL_CAP:
        pool = set(sorted(pool, key=lambda i: -dP[i] * cs.weight(i) / max(s[i], 1e-9))[:REFILL_POOL_CAP])
    added = 0
    while pool:
        best = None
        for i in pool:
            for k in range(len(b.trips)):
                ids = b.trips[k]
                for pos in range(len(ids) + 1):
                    prev = ids[pos - 1] if pos > 0 else b.starts[k]
                    nxt = ids[pos] if pos < len(ids) else 0
                    dt = (metric.dist(prev, i) + metric.dist(i, nxt) - metric.dist(prev, nxt)) / b.v + s[i] \
                        - continuation_bonus(b.inst, prev, i, nxt)
                    den = dP[i] * cs.weight(i) / max(dt, 1.0)
                    if best is not None and den <= best[0]:
                        continue
                    if b.insertion_ok(k, ids[:pos] + [i] + ids[pos:], w[i]):
                        best = (den, i, k, pos)
        if best is None and b.can_open_trip():
            b.open_trip()
            k = len(b.trips) - 1
            for i in pool:
                if b.insertion_ok(k, [i], w[i]):
                    dt = 2 * metric.dist(0, i) / b.v + s[i] + b.refill[k]
                    den = dP[i] * cs.weight(i) / max(dt, EPS)
                    if best is None or den > best[0]:
                        best = (den, i, k, 0)
            if best is None:
                b.close_last_trip()
        if best is None:
            break
        _, i, k, pos = best
        b.trips[k].insert(pos, i)
        pool.discard(i)
        added += 1
    return added


def _compact(b, state):
    keep = [k for k, t in enumerate(b.trips) if t or (k == 0 and state.in_trip)]
    b.trips = [b.trips[k] for k in keep]
    b.starts = [b.starts[k] for k in keep]
    b.start_ends = [b.start_ends[k] for k in keep]
    b.offsets = [b.offsets[k] for k in keep]
    b.refill = [b.refill[k] for k in keep]
    n_new = len(b.trips) - (1 if state.in_trip else 0)
    b.new_trips_left = b.cs.K_max - state.trips_started - n_new
