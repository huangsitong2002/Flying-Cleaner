"""飞行中事件（关区、开区、截止时间、限水、限趟、加任务、撤销）及其对应的约束集。"""
from dataclasses import dataclass, field

SUBTRACTIVE = {"zone_close", "deadline", "water_cap", "trip_cap"}
ADDITIVE = {"zone_open", "add_tasks"}


@dataclass
class Event:
    id: str
    kind: str
    t_announce: float
    t_effect: float
    zone: str = None
    panels: set = field(default_factory=set)
    rect: tuple = None
    value: float = None
    mandatory: bool = True
    rho: float = 1.0
    sigma: float = 0.0
    t_hat: float = None
    retracts: str = None
    text: str = ""

    @property
    def direction(self):
        if self.kind in SUBTRACTIVE:
            return "subtractive"
        if self.kind in ADDITIVE:
            return "additive"
        return "corrective"

    def planning_time(self, lam=0.0):
        if self.sigma > 0 and self.t_hat is not None:
            return max(self.t_announce, self.t_hat - lam * self.sigma)
        return self.t_effect


def zone_close(inst, zone, t_announce, t_effect=None, sigma=0.0, t_hat=None, eid=None, text=""):
    return Event(eid or f"close_{zone}@{t_announce:.0f}", "zone_close", t_announce,
                 t_announce if t_effect is None else t_effect, zone=zone, panels=set(inst.zones[zone]),
                 rect=inst.zone_rects[zone], sigma=sigma, t_hat=t_hat, text=text)


def zone_open(inst, zone, t_announce, eid=None, text=""):
    return Event(eid or f"open_{zone}@{t_announce:.0f}", "zone_open", t_announce, t_announce,
                 zone=zone, panels=set(inst.zones[zone]), rect=inst.zone_rects[zone], text=text)


def deadline(t_announce, T_new, sigma=0.0, t_hat=None, eid=None, text=""):
    return Event(eid or f"deadline@{t_announce:.0f}", "deadline", t_announce, T_new, value=T_new,
                 sigma=sigma, t_hat=t_hat, text=text)


def water_cap(t_announce, W_new, eid=None, text=""):
    return Event(eid or f"water@{t_announce:.0f}", "water_cap", t_announce, t_announce, value=W_new, text=text)


def trip_cap(t_announce, K_new, eid=None, text=""):
    return Event(eid or f"trips@{t_announce:.0f}", "trip_cap", t_announce, t_announce, value=K_new, text=text)


def add_tasks(panels, t_announce, mandatory=True, rho=1.0, eid=None, text=""):
    return Event(eid or f"add{len(panels)}@{t_announce:.0f}", "add_tasks", t_announce, t_announce,
                 panels=set(panels), mandatory=mandatory, rho=rho, text=text)


def retract(target_id, t_announce, eid=None, text=""):
    return Event(eid or f"retract_{target_id}@{t_announce:.0f}", "retract", t_announce, t_announce,
                 retracts=target_id, text=text)


def active_events(events):
    retracted = {e.retracts for e in events if e.kind == "retract"}
    return [e for e in events if e.kind != "retract" and e.id not in retracted]


def closure_windows(events, panel=None, zone=None):
    retract_at = {}
    for r in events:
        if r.kind == "retract" and r.retracts is not None:
            retract_at[r.retracts] = min(retract_at.get(r.retracts, float("inf")), r.t_announce)
    out = []
    for e in events:
        if e.kind != "zone_close":
            continue
        if panel is not None and panel not in e.panels:
            continue
        if zone is not None and e.zone != zone:
            continue
        start = e.t_effect
        end = retract_at.get(e.id, float("inf"))
        for o in events:
            if o.kind == "zone_open" and o.zone == e.zone and o.t_effect > start:
                end = min(end, o.t_effect)
        if end > start:
            out.append((start, end, e))
    return out


def closed_at(events, panel, t):
    for s, e, _ in closure_windows(events, panel):
        if s <= t < e or (t == float("inf") and e == float("inf")):
            return True
    return False


def next_closure_start(events, panel, t):
    starts = [s for s, e, _ in closure_windows(events, panel) if s > t]
    return min(starts) if starts else float("inf")


def _reopenings(events):
    return [o for o in events if o.kind == "zone_open"]


def initial_rects(cs0, events, t):
    opened = [o.rect for o in _reopenings(events) if o.t_effect <= t]
    return [r for r in cs0.rects if r not in opened]


def initially_closed(cs0, events, panel, t):
    if panel not in cs0.forbidden:
        return False
    return not any(panel in o.panels and o.t_effect <= t for o in _reopenings(events))


def derive_constraints(cs0, events, now, lam=0.0, belief=True):
    cs = cs0.copy()
    if not belief:
        for o in _reopenings(events):
            if now >= o.t_effect and o.rect in cs0.rects:
                cs.forbidden -= (o.panels & cs0.forbidden)
                cs.rects = [r for r in cs.rects if r != o.rect]
        for s, en, e in closure_windows(events):
            if s <= now < en or (now == float("inf") and en == float("inf")):
                cs.forbidden |= e.panels
                cs.mandatory -= e.panels
                if e.rect not in cs.rects:
                    cs.rects.append(e.rect)
            elif now >= en and e.rect in cs.rects:
                cs.rects = [r for r in cs.rects if r != e.rect]
                cs.forbidden -= e.panels
    for e in active_events(events):
        t_eff = e.planning_time(lam) if belief else e.t_effect
        if e.kind == "zone_close":
            if belief:
                cs.forbidden |= e.panels
                cs.mandatory -= e.panels
                if e.rect not in cs.rects:
                    cs.rects.append(e.rect)
        elif e.kind == "zone_open":
            if belief and now >= t_eff:
                cs.forbidden -= e.panels
                cs.rects = [r for r in cs.rects if r != e.rect]
        elif e.kind == "deadline":
            cs.T_end = min(cs.T_end, t_eff if belief else e.value)
        elif e.kind == "water_cap":
            if belief or now >= e.t_effect:
                cs.W_day = min(cs.W_day, e.value)
        elif e.kind == "trip_cap":
            if belief or now >= e.t_effect:
                cs.K_max = min(cs.K_max, int(e.value))
        elif e.kind == "add_tasks":
            if e.mandatory:
                cs.mandatory |= (e.panels - cs.forbidden)
            for i in e.panels:
                cs.rho[i] = max(cs.rho.get(i, 1.0), e.rho)
    return cs
