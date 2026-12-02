"""RRS（修复—精修—拼接）：消息一到就开始算，先毫秒级修复，认证间隙超过阈值才精修，验证通过后在决策点交接。"""
import time
from dataclasses import dataclass, field

from ..plan import Plan, evaluate, metric_for, trip_schedule, pos_id
from ..solvers.alns import alns_plan
from .gate import certified_gap, plan_value
from .repair import splice_repair

MARGIN = 0.2


@dataclass
class Decision:
    plan: object
    hover_s: float = 0.0
    latency_ms: float = 0.0
    escalated: bool = False
    refine: dict = None
    info: dict = field(default_factory=dict)


class RRSPolicy:
    name = "RRS"

    def __init__(self, tau=0.05, t_cap=1.0, b_max=10.0, lam=0.0, seed=0):
        self.tau, self.t_cap, self.b_max, self.lam, self.seed = tau, t_cap, b_max, lam, seed
        self.hw = 1.0

    def _search(self, inst, cs, st, available, metric, init, limit):
        base = self.t_cap
        t0 = time.perf_counter()
        if limit <= 1.5 * base:
            p, a = alns_plan(inst, cs, st, available, metric=metric, seed=self.seed, time_limit_s=limit, init=init)
            return p, time.perf_counter() - t0, a["iters"]
        best, best_rank, its = None, None, 0
        for j in range(max(1, int(limit / base))):
            left = limit - (time.perf_counter() - t0)
            if left <= 0.05:
                break
            p, a = alns_plan(inst, cs, st, available, metric=metric, seed=self.seed + 31 * j,
                             time_limit_s=min(base, left), init=best if best is not None else init)
            its += a["iters"]
            rk = _rank(evaluate(p, inst, cs, st, metric))
            improved = best_rank is None or rk < (best_rank[0], best_rank[1] - 1e-6)
            if best_rank is None or rk < best_rank:
                best, best_rank = p, rk
            if j >= 1 and not improved:
                break
        return best, time.perf_counter() - t0, its

    def react(self, inst, state, cs, plan, available, elapsed=0.0):
        t0 = time.perf_counter()
        hw = self.hw
        metric = metric_for(inst, cs)
        lead = elapsed
        if not state.in_trip and not state.ready and state.trips_started >= 1:
            lead += inst.params["T_refill"]
        rep, rinfo = splice_repair(plan, inst, cs, state, available, metric=metric)
        rep = _guard(rep, inst, cs, state, plan)
        ubinfo = {}
        gap = certified_gap(rep, inst, cs, state, available, metric=metric, info=ubinfo)
        unmet = rinfo.get("mandatory_unmet") or []
        escalate = gap > self.tau or bool(unmet)
        fast = time.perf_counter() - t0
        hover_fast = max(0.0, fast * hw - lead) / hw
        info = {"gap": gap, "lead_s": round(lead, 2), "repair_value": round(plan_value(rep, inst, cs), 3),
                **ubinfo, **rinfo}
        if not escalate:
            return Decision(rep, hover_s=hover_fast, latency_ms=round(fast * 1000, 2), info={**info, "solve_s": 0.0})

        limit = self.t_cap
        if self.b_max and lead > 0:
            limit = max(limit, min(self.b_max, lead / hw - fast - MARGIN))
        need = (limit + fast) * hw
        if need <= lead + 1e-9:
            new, wall, its = self._search(inst, cs, state, available, metric, rep, limit)
            why = None
            r_new = evaluate(new, inst, cs, state, metric)
            if not r_new["feasible"]:
                new, _ = splice_repair(new, inst, cs, state, available, metric=metric)
                r_new = evaluate(new, inst, cs, state, metric)
                info["respliced"] = True
            if not r_new["feasible"]:
                new, why = rep, "infeasible"
            elif _rank(r_new) > _rank(evaluate(rep, inst, cs, state, metric)):
                new, why = rep, "worse"
            total = time.perf_counter() - t0
            return Decision(new, hover_s=max(0.0, total * hw - lead) / hw, latency_ms=round(total * 1000, 2),
                            escalated=True,
                            info={**info, "alns_iters": its, "handover": "boundary", "rejected": why,
                                  "limit_s": round(limit, 2), "solve_s": round(wall, 4)})

        rem = need - lead
        pending = bool(cs.mandatory - cs.forbidden - state.served)
        if not state.in_trip or pending or unmet:
            planned = max(0.0, hw * (2 * fast + limit + 0.5) - lead)
            st2 = hover_state(state, planned)
            rep2, _ = splice_repair(plan, inst, cs, st2, available, metric=metric)
            new, wall, its = self._search(inst, cs, st2, available, metric, rep2, limit)
            new = _guard(new, inst, cs, st2, rep2)
            total = time.perf_counter() - t0
            return Decision(new, hover_s=max(0.0, total * hw - lead) / hw, latency_ms=round(total * 1000, 2),
                            escalated=True,
                            info={**info, "alns_iters": its, "handover": "hold", "limit_s": round(limit, 2),
                                  "solve_s": round(wall, 4)})

        n_commit, pred = commit_prefix(rep, inst, cs, state, rem, metric)
        if self.b_max:
            limit = max(limit, min(self.b_max, (lead + pred.t - state.t) / hw - fast - MARGIN))
        init = _remainder(rep, n_commit)
        if init.continues != pred.in_trip:
            init = None
        new, wall, its = self._search(inst, cs, pred, available, metric, init, limit)
        ok = evaluate(new, inst, cs, pred, metric)["feasible"]
        t_ready = max(rem, (fast + wall) * hw - lead)
        refine = {"plan": new, "n_commit": n_commit, "t_solve": t_ready / hw} if ok else None
        return Decision(rep, hover_s=hover_fast, latency_ms=round(fast * 1000, 2), escalated=True, refine=refine,
                        info={**info, "alns_iters": its, "handover": "committed", "n_commit": n_commit,
                              "limit_s": round(limit, 2), "solve_s": round(wall, 4)})


def hover_state(state, seconds):
    st = state.copy()
    st.t += seconds
    if st.in_trip:
        st.trip_air += seconds
    return st


def commit_prefix(plan, inst, cs, state, t_solve, metric):
    v = inst.params["v"]
    w = inst.w
    st = state.copy()
    if not plan.trips or not plan.continues:
        st.t += t_solve
        return 0, st
    n = 0
    elapsed = 0.0
    sched = trip_schedule(list(plan.trips[0]), inst, metric, start=st.cur, start_end=st.cur_end, v=v)
    for (i, orient, _entry, _exit, fly, ovh, spray) in sched["legs"]:
        step = fly + ovh + spray
        st.t += step
        st.trip_air += step
        st.trip_water += w[i]
        st.day_water += w[i]
        st.served.add(i)
        st.cur, st.cur_end = i, orient
        n += 1
        elapsed += step
        if elapsed >= t_solve:
            break
    if elapsed < t_solve:
        back = metric.dist(pos_id(st.cur, st.cur_end), 0) / v
        st.t += back
        st.in_trip, st.cur, st.cur_end, st.trip_air, st.trip_water = False, 0, None, 0.0, 0.0
        n = 10 ** 6
        st.t = max(st.t, state.t + t_solve)
    return n, st


def _rank(r):
    return (r["mandatory_missed"] if r["feasible"] else 10 ** 6, -r["value"])


def _remainder(plan, n_commit):
    trips = [list(t) for t in plan.trips]
    if not plan.continues:
        return Plan(trips, False)
    if n_commit >= 10 ** 6:
        return Plan(trips[1:], False)
    return Plan([trips[0][n_commit:]] + trips[1:], True)


def _guard(candidate, inst, cs, state, fallback):
    if evaluate(candidate, inst, cs, state)["feasible"]:
        return candidate
    if evaluate(fallback, inst, cs, state)["feasible"]:
        return fallback.copy()
    return Plan([[]] if state.in_trip else [], state.in_trip)
