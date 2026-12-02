"""执行仿真：按计划逐段飞行，消息到达后在下一个决策点交给策略处理，并在约定边界拼接精修计划。"""
import time

from .. import config as C
from ..geometry import DetourMetric
from ..plan import ConstraintSet, StartState, evaluate, trip_schedule, pos_id
from .events import (derive_constraints, closure_windows, closed_at, next_closure_start, initial_rects,
                     initially_closed)
from .repair import splice_repair

EPS = 1e-6


def simulate(inst, plan0, events, policy, cs0=None, hardware_factor=1.0, log=False):
    cs0 = cs0 or ConstraintSet.from_instance(inst)
    p = inst.params
    v, W_max, B_max, T_refill = p["v"], p["W_max"], p["B_max"], p["T_refill"]
    w, dP = inst.w, inst.dP
    events = sorted(events, key=lambda e: e.t_announce)
    policy.hw = hardware_factor
    known = []
    pending = list(events)
    state = StartState.initial()
    plan = plan0.copy()
    available = set(inst.candidates)
    cs_known = cs0.copy()
    refine = None
    n_done = 0
    metrics = {}
    stats = {"hover_s": 0.0, "hover_air_s": 0.0, "hover_ground_s": 0.0, "solve_s": 0.0, "decisions": [],
             "guard_skips": 0, "closed_skips": 0, "aborted": 0, "battery_violations": 0, "escalations": 0,
             "splices": 0, "refine_rejected": 0, "resplices": 0, "trace": []}

    def phys_metric(now):
        rects = [e.rect for s, en, e in closure_windows(events) if s - EPS <= now < en]
        key = tuple(rects + [r for r in initial_rects(cs0, events, now) if r not in rects])
        m = metrics.get(key)
        if m is None:
            m = metrics[key] = DetourMetric(inst.coords, list(key))
        return m

    def phys_caps(now):
        c = derive_constraints(cs0, events, now, belief=False)
        return c.W_day, c.K_max

    def wait(seconds):
        state.t += seconds
        if state.in_trip:
            state.trip_air += seconds
            stats["hover_air_s"] += seconds
        else:
            stats["hover_ground_s"] += seconds
        stats["hover_s"] += seconds

    def announce(now):
        nonlocal cs_known, plan, refine, n_done
        newly = [e for e in pending if e.t_announce <= now + EPS]
        if not newly:
            return
        for e in newly:
            pending.remove(e)
            known.append(e)
            if e.kind == "add_tasks":
                available.update(e.panels)
        cs_known = derive_constraints(cs0, known, now, lam=policy.lam, belief=True)
        refine = None
        if state.in_trip:
            if not plan.trips:
                plan.trips = [[]]
            plan.continues = True
        else:
            plan.continues = False
        elapsed = max(0.0, now - max(e.t_announce for e in newly))
        airborne = state.in_trip
        dec = policy.react(inst, state, cs_known, plan, available, elapsed)
        plan = dec.plan
        hover = dec.hover_s * hardware_factor
        if hover > 0:
            wait(hover)
        stats["solve_s"] += float(dec.info.get("solve_s", 0.0) or 0.0) * hardware_factor
        stats["decisions"].append({"t": round(now, 1), "events": [e.id for e in newly], "in_trip": airborne,
                                   "latency_ms": dec.latency_ms, "hover_s": round(hover, 2),
                                   "escalated": dec.escalated, **dec.info})
        if dec.escalated:
            stats["escalations"] += 1
        if dec.info.get("handover") == "boundary":
            stats["splices" if dec.info.get("rejected") is None else "refine_rejected"] += 1
            if dec.info.get("respliced"):
                stats["resplices"] += 1
        if dec.refine is not None:
            refine = dict(dec.refine)
            refine["t_ready"] = now + dec.refine["t_solve"] * hardware_factor
            n_done = 0

    def try_splice():
        nonlocal plan, refine
        if refine is None or state.t < refine["t_ready"] - EPS or n_done < refine["n_commit"]:
            return
        cand, refine = refine["plan"], None
        if cand.continues != state.in_trip:
            stats["refine_rejected"] += 1
            return
        r_new = evaluate(cand, inst, cs_known, state)
        if not r_new["feasible"]:
            t_fix = time.perf_counter()
            cand, _ = splice_repair(cand, inst, cs_known, state, available)
            r_new = evaluate(cand, inst, cs_known, state)
            wait((time.perf_counter() - t_fix) * hardware_factor)
            if r_new["feasible"]:
                stats["resplices"] += 1
        if not r_new["feasible"]:
            stats["refine_rejected"] += 1
            return
        cur = plan.copy()
        cur.continues = state.in_trip
        r_cur = evaluate(cur, inst, cs_known, state)
        if (r_new["mandatory_missed"], -r_new["value"]) <= (r_cur["mandatory_missed"], -r_cur["value"] + 1e-6):
            plan = cand.copy()
            stats["splices"] += 1
            if log:
                stats["trace"].append(("splice", round(state.t, 1)))
        else:
            stats["refine_rejected"] += 1

    while True:
        announce(state.t)
        try_splice()
        if not state.in_trip:
            if not plan.trips or state.trips_started >= min(cs_known.K_max, phys_caps(state.t)[1]):
                break
            if not any(plan.trips):
                break
            if state.trips_started >= 1:
                if state.t + T_refill > cs_known.T_end + 0.5:
                    break
                state.t += T_refill
                state.ready = True
                announce(state.t)
                if not any(plan.trips):
                    break
            plan.continues = False
            state.in_trip, state.cur, state.cur_end, state.trip_air, state.trip_water = True, 0, None, 0.0, 0.0
            state.ready = False
            state.trips_started += 1
            if log:
                stats["trace"].append(("takeoff", round(state.t, 1)))
            if state.t > cs_known.T_end + 0.5:
                state.in_trip = False
                break
        if not plan.trips:
            plan.trips = [[]]
            plan.continues = True
        nodes = plan.trips[0]
        m = phys_metric(state.t)
        if not nodes:
            back = m.dist(pos_id(state.cur, state.cur_end), 0) / v
            state.t += back
            state.trip_air += back
            if state.trip_air > B_max + 0.5:
                stats["battery_violations"] += 1
            state.in_trip, state.cur, state.cur_end = False, 0, None
            plan.trips.pop(0)
            plan.continues = False
            n_done = 10 ** 6
            if log:
                stats["trace"].append(("land", round(state.t, 1)))
            continue
        sched = trip_schedule(nodes, inst, m, start=state.cur, start_end=state.cur_end)
        i, orient, _entry, exit_id, fly_in, ovh, spray = sched["legs"][0]
        serve = ovh + spray
        arrive = state.t + fly_in
        done = arrive + serve
        if closed_at(events, i, arrive + EPS) or initially_closed(cs0, events, i, arrive + EPS) \
                or i in cs_known.forbidden:
            nodes.pop(0)
            stats["closed_skips"] += 1
            continue
        t_close = next_closure_start(events, i, arrive)
        fly_out = m.dist(exit_id, 0) / v
        if (state.trip_air + fly_in + serve + fly_out > B_max + EPS or state.trip_water + w[i] > W_max + EPS
                or state.day_water + w[i] > min(cs_known.W_day, phys_caps(arrive)[0]) + EPS
                or done + fly_out > cs_known.T_end + EPS):
            nodes.pop(0)
            stats["guard_skips"] += 1
            continue
        if done > t_close - EPS:
            served_s = max(0.0, t_close - arrive)
            w_spent = min(w[i], max(0.0, served_s - ovh) * C.Q_SPRAY)
            state.trip_air += fly_in + served_s
            state.trip_water += w_spent
            state.day_water += w_spent
            state.t = t_close
            state.cur, state.cur_end = i, None
            nodes.pop(0)
            stats["aborted"] += 1
            continue
        state.t = done
        state.trip_air += fly_in + serve
        state.trip_water += w[i]
        state.day_water += w[i]
        state.served.add(i)
        state.cur, state.cur_end = i, orient
        nodes.pop(0)
        n_done += 1
        if log:
            stats["trace"].append(("serve", i, round(state.t, 1), orient))

    cs_true = derive_constraints(cs0, events, float("inf"), belief=False)
    stats["value"] = round(sum(dP[i] * cs_true.weight(i) for i in state.served), 3)
    stats["late_return"] = bool(state.t > cs_true.T_end + 0.5)
    stats["mandatory_missed"] = len([i for i in cs_true.mandatory if i not in state.served])
    stats["violation"] = bool(stats["late_return"] or stats["battery_violations"])
    for k in ("hover_s", "hover_air_s", "hover_ground_s", "solve_s"):
        stats[k] = round(stats[k], 4)
    stats["served"] = sorted(state.served)
    stats["t_end"] = round(state.t, 2)
    stats["trips"] = state.trips_started
    stats["day_water"] = round(state.day_water, 3)
    return stats
