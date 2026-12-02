"""语言接口：把调度员的一句话解析成结构化事件；收紧约束的立即采纳，放宽、新增和撤销的等复述确认后再采纳。"""
import dataclasses

from .. import config as C
from ..inflight import events as E
from .llm import make_client, chat, extract_json
from .prompt import SYSTEM, build_prompt
from .schema import canonicalize


def site_context(inst, clock="10:05", water_left=None, trips_left=None):
    brow, bcol = C.BLOCKS[inst.scale]
    return {"clock": clock, "blocks": brow * bcol, "rows_per_block": C.SCALES[inst.scale][0] // brow,
            "base_water_L": round(inst.params["W_day"] if water_left is None else water_left),
            "trips_left": inst.params["K_max"] if trips_left is None else trips_left}


def parse_message(text, site, client=None, model=None):
    raw, latency = chat(client or make_client(), build_prompt(text, site), system=SYSTEM, model=model)
    parsed = canonicalize(extract_json(raw))
    parsed["latency_s"] = round(latency, 3)
    return parsed


def targets_to_panels(inst, targets):
    ids = set()
    for t in targets:
        if t in inst.zones:
            ids |= set(inst.zones[t])
        elif t.startswith("INV") and t[3:].isdigit():
            ids |= set(inst.blocks.get(int(t[3:]), set()))
        elif t in inst.strings:
            ids |= set(inst.strings[t])
    return ids


def _retracted(known, e):
    kind = e.get("of") or "zone_close"
    for k in reversed(E.active_events(known)):
        if k.kind == kind and (e.get("zone") is None or k.zone == e["zone"]):
            return k
    return None


def to_events(inst, parsed, t_msg, T, water_used=0.0, trips_started=1, known=(), land_now=None, minute_s=60.0):
    out = []
    for k, e in enumerate(parsed["events"]):
        kind = e["kind"]
        t_eff = max(t_msg, t_msg + minute_s * (e.get("t_min") or 0.0))
        if kind == "deadline" and not (e.get("t_min") or 0.0) and not e.get("sigma") and land_now is not None:
            t_eff = max(t_msg, land_now)
        if kind == "zone_close" and e.get("zone") in inst.zone_rects:
            ev = E.zone_close(inst, e["zone"], t_msg, t_effect=t_eff, eid=f"close_{e['zone']}_{k}")
            if e.get("sigma"):
                ev.sigma, ev.t_hat = C.SIGMA_SHARE * T, ev.t_effect
            out.append(ev)
        elif kind == "zone_open" and e.get("zone") in inst.zone_rects:
            ev = E.zone_open(inst, e["zone"], t_msg, eid=f"open_{e['zone']}_{k}")
            ev.t_effect = t_eff
            out.append(ev)
        elif kind == "deadline":
            ev = E.deadline(t_msg, t_eff, eid=f"deadline_{k}")
            if e.get("sigma"):
                ev.sigma, ev.t_hat = C.SIGMA_SHARE * T, ev.t_effect
            out.append(ev)
        elif kind == "water_cap" and e.get("value") is not None:
            out.append(E.water_cap(t_msg, water_used + e["value"], eid=f"water_{k}"))
        elif kind == "trip_cap" and e.get("value") is not None:
            out.append(E.trip_cap(t_msg, trips_started + int(e["value"]), eid=f"trips_{k}"))
        elif kind == "add_tasks":
            ids = targets_to_panels(inst, e.get("targets") or [])
            if ids:
                must = bool(e.get("mandatory", True))
                out.append(E.add_tasks(ids, t_msg, mandatory=must, rho=1.0 if must else C.RHO_BOOST, eid=f"add_{k}"))
        elif kind == "retract":
            target = _retracted(known, e)
            if target is not None:
                out.append(E.retract(target.id, t_msg, eid=f"retract_{k}"))
            elif (e.get("of") or "zone_close") == "zone_close" and e.get("zone") in inst.zone_rects:
                out.append(E.zone_open(inst, e["zone"], t_msg, eid=f"open_{e['zone']}_{k}"))
    return out


def adopt(events, ask_back=None):
    if ask_back:
        return [], []
    now = [e for e in events if e.direction == "subtractive"]
    pending = [e for e in events if e.direction != "subtractive"]
    return now, pending


def confirm(pending, t_confirm):
    return [dataclasses.replace(e, t_announce=t_confirm, panels=set(e.panels)) for e in pending]
