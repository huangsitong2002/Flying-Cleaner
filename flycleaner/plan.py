"""计划、飞行状态和约束的数据结构，以及统一的计划核算与可行性验证。"""
from dataclasses import dataclass, field

from .geometry import DetourMetric

EPS = 1e-6
END_BASE = 1_000_000


def end_id(i, side):
    return END_BASE + 2 * i + (1 if side == "R" else 0)


def pos_id(cur, cur_end):
    if cur and cur_end in ("L", "R"):
        return end_id(cur, cur_end)
    return cur


def row_neighbours(inst):
    nb = getattr(inst, "_row_nbrs", None)
    if nb is None:
        nb = {}
        pitch = inst.params["pitch_x"]
        rows = {}
        for p in inst.panels:
            rows.setdefault(round(p.y, 3), []).append(p)
        for ps in rows.values():
            ps.sort(key=lambda q: q.x)
            for a, b in zip(ps[:-1], ps[1:]):
                if abs((b.x - a.x) - pitch) < 1e-3:
                    nb.setdefault(a.id, set()).add(b.id)
                    nb.setdefault(b.id, set()).add(a.id)
        inst._row_nbrs = nb
    return nb


def row_neighbour(inst, a, b, side):
    if not a or not b or a == b or b not in row_neighbours(inst).get(a, ()):
        return False
    dx = inst.coords[b][0] - inst.coords[a][0]
    return (dx > 0) == (side == "R")


def adjacent(inst, a, b):
    return bool(a) and bool(b) and b in row_neighbours(inst).get(a, ())


def continuation_bonus(inst, prev, i, nxt=0):
    if adjacent(inst, prev, i) or adjacent(inst, i, nxt):
        p = inst.params
        return p["tau_0"] + p["pitch_x"] / p["v"]
    return 0.0


@dataclass
class StartState:
    t: float = 0.0
    cur: int = 0
    in_trip: bool = False
    trip_air: float = 0.0
    trip_water: float = 0.0
    trips_started: int = 0
    day_water: float = 0.0
    served: set = field(default_factory=set)
    cur_end: str = None
    ready: bool = False

    @staticmethod
    def initial():
        return StartState()

    def copy(self):
        return StartState(self.t, self.cur, self.in_trip, self.trip_air, self.trip_water,
                          self.trips_started, self.day_water, set(self.served), self.cur_end, self.ready)


@dataclass
class ConstraintSet:
    forbidden: set
    rects: list
    T_end: float
    W_day: float
    K_max: int
    mandatory: set = field(default_factory=set)
    rho: dict = field(default_factory=dict)

    @staticmethod
    def from_instance(inst):
        return ConstraintSet(set(), [], float(inst.params["T_shift"]), float(inst.params["W_day"]),
                             int(inst.params["K_max"]))

    @staticmethod
    def unbounded(inst):
        return ConstraintSet(set(), [], float("inf"), float("inf"), 10 ** 6)

    def copy(self):
        return ConstraintSet(set(self.forbidden), list(self.rects), self.T_end, self.W_day, self.K_max,
                             set(self.mandatory), dict(self.rho))

    def weight(self, i):
        return self.rho.get(i, 1.0)


@dataclass
class Plan:
    trips: list
    continues: bool = False

    def copy(self):
        return Plan([list(t) for t in self.trips], self.continues)

    def panels(self):
        return [i for t in self.trips for i in t]

    @staticmethod
    def empty():
        return Plan([], False)


def metric_for(inst, cs):
    return DetourMetric(inst.coords, cs.rects)


def order_trips(plan, inst, cs, metric=None):
    lead = 1 if plan.continues and plan.trips else 0
    head, tail = plan.trips[:lead], [t for t in plan.trips[lead:] if t]
    if len(tail) < 2:
        return Plan([list(t) for t in head + tail], plan.continues)
    metric = metric or metric_for(inst, cs)
    dP = inst.dP

    def key(t):
        ft, st, _ = trip_cost(t, inst, metric)
        val = sum(dP[i] * cs.weight(i) for i in t)
        return (0 if any(i in cs.mandatory for i in t) else 1, -val / max(ft + st, 1e-9))

    return Plan([list(t) for t in head] + sorted(tail, key=key), plan.continues)


def trip_schedule(nodes, inst, metric, start=0, start_end=None, v=None):
    p = inst.params
    v = v or p["v"]
    s, w = inst.s, inst.w
    water = sum(w[i] for i in nodes)
    tau0 = p["tau_0"]
    start_pos = pos_id(start, start_end)
    prev_u = start if (start and start_end in ("L", "R")) else None
    prev_cost = {start_end: 0.0}
    prev_pos = {start_end: start_pos}
    layers = []
    for i in nodes:
        ends = {"L": end_id(i, "L"), "R": end_id(i, "R")}
        spray = s[i] - tau0
        layer = {}
        for o in ("R", "L"):
            entry = ends["L" if o == "R" else "R"]
            best = None
            for ps, pc in prev_cost.items():
                if prev_u is not None and ps == o and row_neighbour(inst, prev_u, i, o):
                    fly, ovh = 0.0, 0.0
                else:
                    fly, ovh = metric.dist(prev_pos[ps], entry) / v, tau0
                c = pc + fly + ovh + spray
                if best is None or c < best[0] - 1e-12:
                    best = (c, ps, fly, ovh)
            layer[o] = best
        layers.append(layer)
        prev_cost = {o: layer[o][0] for o in layer}
        prev_pos = {o: ends[o] for o in layer}
        prev_u = i
    if not nodes:
        back = metric.dist(start_pos, 0) / v
        return {"flight": back, "service": 0.0, "water": 0.0, "back_fly": back, "end": None, "legs": []}
    best_o, best_tot = None, float("inf")
    for o, c in prev_cost.items():
        tot = c + metric.dist(prev_pos[o], 0) / v
        if tot < best_tot - 1e-12:
            best_o, best_tot = o, tot
    back = metric.dist(prev_pos[best_o], 0) / v
    orients = [None] * len(nodes)
    o = best_o
    for k in range(len(nodes) - 1, -1, -1):
        orients[k] = o
        o = layers[k][o][1]
    legs = []
    for k, i in enumerate(nodes):
        o = orients[k]
        _, _, fly, ovh = layers[k][o]
        legs.append((i, o, end_id(i, "L" if o == "R" else "R"), end_id(i, o), fly, ovh, s[i] - tau0))
    flight = sum(l[4] for l in legs) + back
    service = sum(l[5] + l[6] for l in legs)
    return {"flight": flight, "service": service, "water": water, "back_fly": back, "end": orients[-1],
            "legs": legs}


def trip_cost(nodes, inst, metric, start=0, v=None, start_end=None):
    sc = trip_schedule(nodes, inst, metric, start, start_end, v or inst.params["v"])
    return sc["flight"], sc["service"], sc["water"]


def evaluate(plan, inst, cs, state, metric=None, tol=1e-3):
    metric = metric or metric_for(inst, cs)
    p = inst.params
    v, W_max, B_max, T_refill = p["v"], p["W_max"], p["B_max"], p["T_refill"]
    dP = inst.dP
    issues = []
    t = state.t
    water_day = state.day_water
    trips_started = state.trips_started
    value, cleaned, flight, service, water_new = 0.0, 0, 0.0, 0.0, 0.0
    seen = set(state.served)
    per_trip = []
    for k, nodes in enumerate(plan.trips):
        cont = plan.continues and k == 0
        if not nodes and not cont:
            continue
        start = state.cur if cont else 0
        start_end = state.cur_end if cont else None
        air0 = state.trip_air if cont else 0.0
        wat0 = state.trip_water if cont else 0.0
        if cont and not state.in_trip:
            issues.append("CONTINUES_WITHOUT_TRIP")
        if not cont:
            if trips_started >= cs.K_max:
                issues.append(f"TRIPS_EXCEEDED(k={k})")
            if trips_started >= 1 and not (state.ready and not state.in_trip and trips_started == state.trips_started):
                t += T_refill
            trips_started += 1
        for i in nodes:
            if i in seen:
                issues.append(f"DUPLICATE({i})")
            seen.add(i)
            if i in cs.forbidden:
                issues.append(f"FORBIDDEN({i})")
            if i not in inst._by_id:
                issues.append(f"UNKNOWN({i})")
        ft, st, wt = trip_cost(nodes, inst, metric, start=start, v=v, start_end=start_end)
        air = air0 + ft + st
        wat = wat0 + wt
        if air > B_max + tol:
            issues.append(f"AIRTIME_EXCEEDED(k={k},{air:.1f}>{B_max})")
        if wat > W_max + tol:
            issues.append(f"TANK_EXCEEDED(k={k},{wat:.2f}>{W_max})")
        t += ft + st
        flight += ft
        service += st
        water_new += wt
        water_day += wt
        value += sum(dP[i] * cs.weight(i) for i in nodes)
        cleaned += len(nodes)
        per_trip.append({"start": start, "n": len(nodes), "air": round(air, 2), "water": round(wat, 3)})
    if t > cs.T_end + max(0.5, tol):
        issues.append(f"DEADLINE_EXCEEDED({t:.1f}>{cs.T_end:.1f})")
    if water_day > cs.W_day + tol:
        issues.append(f"WATER_DAY_EXCEEDED({water_day:.2f}>{cs.W_day:.2f})")
    missing = [i for i in cs.mandatory if i not in seen and i not in cs.forbidden]
    if missing:
        issues.append(f"MANDATORY_MISSED({len(missing)})")
    return {"feasible": not [x for x in issues if not x.startswith("MANDATORY")],
            "issues": issues, "value": round(value, 4), "cleaned": cleaned,
            "mission_time": round(t, 3), "water": round(water_new, 4), "day_water": round(water_day, 4),
            "trips": trips_started, "flight_time": round(flight, 2), "service_time": round(service, 2),
            "mandatory_missed": len(missing), "per_trip": per_trip}
