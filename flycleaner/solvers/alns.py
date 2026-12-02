"""ALNS（自适应大邻域搜索）：班前规划和飞行中精修共用的求解器。"""
import math
import random
import time

from ..plan import Plan, metric_for, trip_cost, continuation_bonus, order_trips
from .greedy import greedy_plan

EPS = 1e-9


def alns_plan(inst, cs, state, available, metric=None, iters=None, seed=0, time_limit_s=None, init=None):
    metric = metric or metric_for(inst, cs)
    rng = random.Random(seed)
    p = inst.params
    v, W_max, B_max, T_refill = p["v"], p["W_max"], p["B_max"], p["T_refill"]
    time_left = cs.T_end - state.t
    water_left = cs.W_day - state.day_water
    new_trips_left = cs.K_max - state.trips_started
    dP, s, w = inst.dP, inst.s, inst.w
    cand = [i for i in available if i not in cs.forbidden and i not in state.served and dP[i] > 0]
    cand_set = set(cand)
    val = {i: dP[i] * cs.weight(i) for i in cand}
    mand = set(i for i in cs.mandatory if i in val)
    cont = state.in_trip
    d = metric.dist

    def start_of(k):
        return state.cur if (cont and k == 0) else 0

    def offsets(k):
        return (state.trip_air, state.trip_water) if (cont and k == 0) else (0.0, 0.0)

    def refill_of(k):
        if cont and k == 0:
            return 0.0
        n_new_before = k - (1 if cont else 0)
        if state.ready and not cont and n_new_before == 0:
            return 0.0
        return T_refill if (state.trips_started + n_new_before) >= 1 else 0.0

    def trip_aggs(k, nodes):
        a0, w0 = offsets(k)
        ft, srv, wat = trip_cost(nodes, inst, metric, start=start_of(k), v=v,
                                 start_end=(state.cur_end if (cont and k == 0) else None))
        return a0 + ft + srv, w0 + wat, ft + srv + refill_of(k)

    def metrics(trips):
        tot_t = tot_w = rec = 0.0
        ok = True
        n_new = 0
        sel = set()
        for k, t in enumerate(trips):
            if not t and not (cont and k == 0):
                continue
            air, wat, clock = trip_aggs(k, t)
            if air > B_max + 1e-6 or wat > W_max + 1e-6:
                ok = False
            tot_t += clock
            tot_w += wat - offsets(k)[1]
            rec += sum(val[i] for i in t)
            sel.update(t)
            if not (cont and k == 0):
                n_new += 1
        if tot_t > time_left + 1e-3 or tot_w > water_left + 1e-6 or n_new > new_trips_left:
            ok = False
        if not mand <= sel:
            ok = False
        return {"rec": rec, "time": tot_t, "water": tot_w, "n_new": n_new, "feasible": ok}

    def greedy_repair(trips, pool):
        aggs = [trip_aggs(k, t) for k, t in enumerate(trips)]
        cur_time = sum(a[2] for a in aggs)
        cur_water = sum(aggs[k][1] - offsets(k)[1] for k in range(len(trips)))
        n_new = sum(1 for k in range(len(trips)) if not (cont and k == 0))

        def best_insertion(i, earliest=False):
            best = None
            for k, t in enumerate(trips):
                if earliest and best is not None:
                    return best
                air, wat, _ = aggs[k]
                if wat + w[i] > W_max + 1e-6:
                    continue
                seq = [start_of(k)] + t + [0]
                for pos in range(len(seq) - 1):
                    a, c = seq[pos], seq[pos + 1]
                    dt = (d(a, i) + d(i, c) - d(a, c)) / v + s[i] - continuation_bonus(inst, a, i, c)
                    if air + dt > B_max + 1e-6 or cur_time + dt > time_left + 1e-3:
                        continue
                    if best is None or dt < best[0]:
                        best = (dt, k, pos)
            if earliest and best is not None:
                return best
            if n_new < new_trips_left and w[i] <= W_max + 1e-6:
                k_new = len(trips)
                air0 = 2 * d(0, i) / v + s[i]
                dt = air0 + refill_of(k_new)
                if air0 <= B_max + 1e-6 and cur_time + dt <= time_left + 1e-3:
                    if best is None or dt < best[0]:
                        best = (dt, -1, 0)
            return best

        def apply(i, ins):
            nonlocal cur_time, cur_water, n_new
            _, k, pos = ins
            if k == -1:
                trips.append([i])
                k = len(trips) - 1
                new = trip_aggs(k, trips[k])
                dt = new[2]
                if new[0] > B_max + 1e-6 or cur_time + dt > time_left + 1e-3:
                    trips.pop()
                    return False
                aggs.append(new)
                n_new += 1
            else:
                trips[k].insert(pos, i)
                new = trip_aggs(k, trips[k])
                dt = new[2] - aggs[k][2]
                if new[0] > B_max + 1e-6 or cur_time + dt > time_left + 1e-3:
                    trips[k].pop(pos)
                    return False
                aggs[k] = new
            cur_time += dt
            cur_water += w[i]
            return True

        pool = set(pool)
        for i in sorted((j for j in pool if j in mand), key=lambda j: -val[j]):
            if cur_water + w[i] > water_left + 1e-6:
                return trips, False
            ins = best_insertion(i, earliest=True)
            if ins is None or not apply(i, ins):
                return trips, False
            pool.discard(i)
        while pool:
            choice = None
            for i in pool:
                if cur_water + w[i] > water_left + 1e-6:
                    continue
                ins = best_insertion(i)
                if ins is None:
                    continue
                score = val[i] / max(ins[0], 1e-6)
                if choice is None or score > choice[0]:
                    choice = (score, i, ins)
            if choice is None:
                break
            _, i, ins = choice
            apply(i, ins)
            pool.discard(i)
        return trips, True

    def two_opt(k, t):
        if len(t) < 3:
            return t
        seq = [start_of(k)] + t + [0]
        improved = True
        while improved:
            improved = False
            for a in range(1, len(seq) - 2):
                for c in range(a + 1, len(seq) - 1):
                    if d(seq[a - 1], seq[a]) + d(seq[c], seq[c + 1]) > d(seq[a - 1], seq[c]) + d(seq[a], seq[c + 1]) + 1e-9:
                        seq[a:c + 1] = seq[a:c + 1][::-1]
                        improved = True
        return seq[1:-1]

    def selected(trips):
        return [i for t in trips for i in t]

    def removable(trips):
        return [i for i in selected(trips) if i not in mand]

    def movable(trips):
        return selected(trips)

    def random_remove(trips, q):
        sel = movable(trips)
        rng.shuffle(sel)
        rem = set(sel[:q])
        return [[i for i in t if i not in rem] for t in trips]

    def worst_remove(trips, q):
        scored = []
        for k, t in enumerate(trips):
            seq = [start_of(k)] + t + [0]
            for idx in range(1, len(seq) - 1):
                a, i, c = seq[idx - 1], seq[idx], seq[idx + 1]
                if i in mand:
                    continue
                saving = (d(a, i) + d(i, c) - d(a, c)) / v + s[i]
                scored.append((val[i] / max(saving, 1e-6), i))
        scored.sort()
        rem = set(i for _, i in scored[:q])
        return [[i for i in t if i not in rem] for t in trips]

    def shaw_remove(trips, q):
        sel = movable(trips)
        if not sel:
            return trips
        seed_p = rng.choice(sel)
        sel.sort(key=lambda j: d(seed_p, j))
        rem = set(sel[:q])
        return [[i for i in t if i not in rem] for t in trips]

    def clean(trips):
        return [t for k, t in enumerate(trips) if t or (cont and k == 0)]

    g_plan, _ = greedy_plan(inst, cs, state, available, metric=metric)
    g_trips = [list(t) for t in g_plan.trips]
    if cont and not g_trips:
        g_trips = [[]]
    if init is None:
        cur = g_trips
    else:
        cur = [list(t) for t in init.trips]
        if cont and not cur:
            cur = [[]]
        mi, mg = metrics(cur), metrics(g_trips)
        if mg["feasible"] and (not mi["feasible"] or mg["rec"] > mi["rec"] + 1e-9):
            cur = g_trips
    m0 = metrics(cur)
    cur_rec = m0["rec"] if m0["feasible"] else -1.0
    best, best_rec = [list(t) for t in cur], cur_rec

    n = len(cand)
    if iters is None:
        iters = 1500 if n <= 120 else 700
    ops = [random_remove, worst_remove, shaw_remove]
    wts = [1.0, 1.0, 1.0]
    T = max(1.0, abs(best_rec) * 0.05)
    cool = (1e-3) ** (1.0 / max(1, iters))
    t0 = time.perf_counter()
    it = 0
    for it in range(iters):
        if time_limit_s is not None and time.perf_counter() - t0 > time_limit_s:
            break
        sel = movable(cur)
        if not sel and not (cand_set - set(selected(cur))):
            break
        q = rng.randint(1, max(1, min(len(sel), int(0.3 * len(sel)) + 1))) if sel else 0
        di = _roulette(wts, rng)
        trial = ops[di]([list(t) for t in cur], q) if q else [list(t) for t in cur]
        trial = [two_opt(k, t) for k, t in enumerate(trial)]
        pool = cand_set - set(selected(trial))
        trial, ok = greedy_repair(trial, pool)
        trial = clean(trial)
        m = metrics(trial)
        if not ok or not m["feasible"]:
            wts[di] *= 0.99
            continue
        new_rec = m["rec"]
        accept = new_rec > cur_rec - 1e-9 or (T > 1e-9 and rng.random() < math.exp((new_rec - cur_rec) / T))
        reward = 0.0
        if accept:
            reward = 0.3
            cur, cur_rec = trial, new_rec
            if new_rec > best_rec + 1e-9:
                best, best_rec, reward = [list(t) for t in trial], new_rec, 1.0
        wts[di] = 0.95 * wts[di] + 0.5 * reward
        T *= cool
    plan = order_trips(Plan([list(t) for t in clean(best)], cont), inst, cs, metric)
    return plan, {"iters": it + 1, "rec": round(best_rec, 4), "wall_s": round(time.perf_counter() - t0, 3)}


def _roulette(weights, rng):
    tot = sum(weights)
    r = rng.random() * tot
    c = 0.0
    for i, wt in enumerate(weights):
        c += wt
        if r <= c:
            return i
    return len(weights) - 1
