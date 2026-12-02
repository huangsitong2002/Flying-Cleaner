"""消息解析结果的字段规范：把大模型返回的 JSON 归一化成固定格式。"""
import re

KINDS = {"zone_close", "zone_open", "deadline", "water_cap", "trip_cap", "add_tasks", "retract"}
_ZONES = {"NW": "NW", "NE": "NE", "SW": "SW", "SE": "SE",
          "NORTHWEST": "NW", "NORTHEAST": "NE", "SOUTHWEST": "SW", "SOUTHEAST": "SE"}


def _zone(z):
    if z is None:
        return None
    z = str(z).strip().upper()
    z = z[4:] if z.startswith("THE ") else z
    z = z.replace("-", "").replace(" ", "").replace("ZONE", "").replace("SECTOR", "").replace("AREA", "")
    return _ZONES.get(z)


def _target(t):
    if _zone(t):
        return _zone(t)
    t = str(t).strip().upper()
    m = re.match(r"^(?:INVERTER|INV)?\s*(?:NO\.?|#)?\s*(\d+)$", t)
    if m:
        return f"INV{int(m.group(1))}"
    m = re.match(r"^B?(\d+)\s*[-_ ]?\s*R?(\d+)$", t)
    if m:
        return f"B{int(m.group(1))}-R{int(m.group(2))}"
    m = re.search(r"B(\d+).*?R(\d+)", t)
    if m:
        return f"B{int(m.group(1))}-R{int(m.group(2))}"
    m = re.search(r"INV(\d+)", t)
    if m:
        return f"INV{int(m.group(1))}"
    return t


def _num(x):
    try:
        return None if x is None else float(x)
    except (TypeError, ValueError):
        return None


def canonicalize(raw):
    out = {"events": [], "ask_back": None, "readback": ""}
    if not isinstance(raw, dict):
        return out
    ab = raw.get("ask_back")
    out["ask_back"] = str(ab).strip() if ab not in (None, "", False, "null") else None
    out["readback"] = str(raw.get("readback") or "")
    for e in raw.get("events") or []:
        if not isinstance(e, dict):
            continue
        kind = str(e.get("kind") or "").strip()
        if kind not in KINDS:
            continue
        ev = {"kind": kind, "zone": _zone(e.get("zone")),
              "targets": sorted({_target(t) for t in (e.get("targets") or []) if str(t).strip()}),
              "t_type": str(e.get("t_type") or "now"), "t_min": _num(e.get("t_min")),
              "sigma": 1 if e.get("sigma") in (1, True, "1", "true") or _num(e.get("sigma")) not in (None, 0.0) else 0,
              "value": _num(e.get("value")), "mandatory": bool(e.get("mandatory", True)), "of": e.get("of")}
        if ev["t_type"] == "fuzzy":
            ev["sigma"] = 1
        if ev["t_min"] is None and ev["t_type"] == "now":
            ev["t_min"] = 0.0
        if kind == "deadline" and ev["value"] is None:
            ev["value"] = ev["t_min"]
        if kind == "deadline" and ev["t_min"] is None:
            ev["t_min"] = ev["value"]
        if kind == "add_tasks" and ev["zone"] and not ev["targets"]:
            ev["targets"] = [ev["zone"]]
        out["events"].append(ev)
    return out
