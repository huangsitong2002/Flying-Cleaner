"""按价值密度的贪心构造，可从任意飞行中状态出发。"""
from ..plan import Plan, metric_for, trip_cost, continuation_bonus, order_trips

EPS = 1e-9


class PlanBuilder:

    def __init__(self, inst, cs, state, metric):
        p = inst.params
        self.inst, self.cs, self.state, self.metric = inst, cs, state, metric
        self.v, self.W_max, self.B_max, self.T_refill = p["v"], p["W_max"], p["B_max"], p["T_refill"]
        self.time_left = cs.T_end - state.t
        self.water_left = cs.W_day - state.day_water
        self.new_trips_left = cs.K_max - state.trips_started
        self.trips, self.starts, self.offsets, self.refill, self.start_ends = [], [], [], [], []
        self._cache = {}
        if state.in_trip:
            self.trips.append([])
            self.starts.append(state.cur)
            self.start_ends.append(state.cur_end)
            self.offsets.append((state.trip_air, state.trip_water))
            self.refill.append(0.0)

    def trip_air_water(self, k, nodes=None):
        nodes = self.trips[k] if nodes is None else nodes
        key = (self.starts[k], self.start_ends[k], self.offsets[k], tuple(nodes))
        r = self._cache.get(key)
        if r is None:
            ft, st, wt = trip_cost(nodes, self.inst, self.metric, start=self.starts[k], start_end=self.start_ends[k])
            a0, w0 = self.offsets[k]
            r = (a0 + ft + st, w0 + wt, ft + st)
            self._cache[key] = r
        return r

    def total_time(self, k_override=None, nodes=None):
        tot = 0.0
        for k in range(len(self.trips)):
            n = nodes if (k_override == k) else self.trips[k]
            tot += self.trip_air_water(k, n)[2] + self.refill[k]
        return tot

    def total_water(self):
        return sum(self.trip_air_water(k)[1] - self.offsets[k][1] for k in range(len(self.trips)))

    def can_open_trip(self):
        return self.new_trips_left > 0

    def open_trip(self):
        n_new_before = len(self.trips) - (1 if self.state.in_trip else 0)
        pays_refill = (self.state.trips_started + n_new_before) >= 1 and not (
            self.state.ready and not self.state.in_trip and n_new_before == 0)
        self.trips.append([])
        self.starts.append(0)
        self.start_ends.append(None)
        self.offsets.append((0.0, 0.0))
        self.refill.append(self.T_refill if pays_refill else 0.0)
        self.new_trips_left -= 1

    def close_last_trip(self):
        self.trips.pop(); self.starts.pop(); self.start_ends.pop(); self.offsets.pop(); self.refill.pop()
        self.new_trips_left += 1

    def insertion_ok(self, k, nodes_after, extra_water):
        air, wat, _ = self.trip_air_water(k, nodes_after)
        if air > self.B_max + EPS or wat > self.W_max + EPS:
            return False
        if self.total_time(k, nodes_after) > self.time_left + EPS:
            return False
        return self.total_water() + extra_water <= self.water_left + EPS

    def to_plan(self):
        out = [list(t) for k, t in enumerate(self.trips) if t or (k == 0 and self.state.in_trip)]
        return Plan(out, self.state.in_trip)


def greedy_plan(inst, cs, state, available, metric=None):
    metric = metric or metric_for(inst, cs)
    b = PlanBuilder(inst, cs, state, metric)
    dP, s, w = inst.dP, inst.s, inst.w
    U = {i for i in available if i not in cs.forbidden and i not in state.served and dP[i] > 0}

    def fly(a, c):
        return metric.dist(a, c) / b.v

    unmet = []
    for i in sorted((j for j in cs.mandatory if j in U), key=lambda j: -dP[j]):
        best = None
        for k in range(len(b.trips)):
            for pos in range(len(b.trips[k]) + 1):
                cand = b.trips[k][:pos] + [i] + b.trips[k][pos:]
                if b.insertion_ok(k, cand, w[i]):
                    dt = b.total_time(k, cand) - b.total_time()
                    if best is None or dt < best[0]:
                        best = (dt, k, pos)
        if best is None and b.can_open_trip():
            b.open_trip()
            k = len(b.trips) - 1
            if b.insertion_ok(k, [i], w[i]):
                best = (0.0, k, 0)
            else:
                b.close_last_trip()
        if best is None:
            unmet.append(i)
            continue
        b.trips[best[1]].insert(best[2], i)
        U.discard(i)

    if not b.trips:
        if not b.can_open_trip():
            return order_trips(b.to_plan(), inst, cs, metric), {"mandatory_unmet": unmet}
        b.open_trip()
    k = len(b.trips) - 1
    while True:
        cur = b.trips[k][-1] if b.trips[k] else b.starts[k]
        best, best_den = None, -1.0
        for i in U:
            marg = fly(cur, i) + s[i] + fly(i, 0) - fly(cur, 0) - continuation_bonus(inst, cur, i)
            den = dP[i] * cs.weight(i) / max(marg, 1.0)
            if den <= best_den:
                continue
            if b.insertion_ok(k, b.trips[k] + [i], w[i]):
                best_den, best = den, i
        if best is not None:
            b.trips[k].append(best)
            U.discard(best)
            continue
        if not U or not b.can_open_trip():
            break
        b.open_trip()
        k = len(b.trips) - 1
        if b.total_time() > b.time_left + EPS:
            b.close_last_trip()
            break
    return order_trips(b.to_plan(), inst, cs, metric), {"mandatory_unmet": unmet}
