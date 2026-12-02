"""解析飞行中消息用的提示词（逐子句判断，附示例）。"""
import json

SYSTEM = "You are the language interface of a UAV photovoltaic-cleaning mission planner. Output STRICT JSON only."

EXAMPLES = [
    ("South-west was locked down at 9:50 already, no flying over that sector.",
     {"clauses": [{"text": "South-west locked down at 9:50 already, no flying over it", "binds_today": True,
                   "why": "closure already in effect"}],
      "events": [{"kind": "zone_close", "zone": "SW", "targets": [], "t_type": "now", "t_min": 0, "sigma": 0, "value": None,
                  "mandatory": True, "of": None}], "ask_back": None, "readback": "South-west closed, avoiding it from now on."}),
    ("North-east sector shuts in roughly thirty minutes, exact time to be confirmed.",
     {"clauses": [{"text": "North-east shuts in roughly thirty minutes", "binds_today": True,
                   "why": "future closure, uncertain timing"}],
      "events": [{"kind": "zone_close", "zone": "NE", "targets": [], "t_type": "fuzzy", "t_min": 30, "sigma": 1, "value": None,
                  "mandatory": True, "of": None}], "ask_back": None,
      "readback": "North-east closes in about 30 minutes, time uncertain."}),
    ("Water for today from here on: five jerrycans, six litres apiece.",
     {"clauses": [{"text": "five jerrycans, six litres apiece", "binds_today": True, "why": "water ration = 5 x 6 L"}],
      "events": [{"kind": "water_cap", "zone": None, "targets": [], "t_type": "now", "t_min": 0, "sigma": 0, "value": 30,
                  "mandatory": True, "of": None}], "ask_back": None, "readback": "Remaining water today: 30 litres."}),
    ("Land by 10:20. Correction, 10:25.",
     {"clauses": [{"text": "Land by 10:20", "binds_today": False, "why": "corrected by the next clause"},
                  {"text": "Correction, 10:25", "binds_today": True, "why": "final deadline 10:25 = 20 min after 10:05"}],
      "events": [{"kind": "deadline", "zone": None, "targets": [], "t_type": "clock", "t_min": 20, "sigma": 0, "value": 20,
                  "mandatory": True, "of": None}], "ask_back": None, "readback": "Return to land by 10:25."}),
    ("Nothing wrong in the SE after all, false alarm, proceed as before.",
     {"clauses": [{"text": "Nothing wrong in the SE, false alarm", "binds_today": False, "why": "negation: nothing changes"}],
      "events": [], "ask_back": None, "readback": "South-east unchanged, continuing the plan."}),
    ("Everything on INV4 is required today; B1 row 4 gets priority as well.",
     {"clauses": [{"text": "Everything on INV4 is required today", "binds_today": True, "why": "mandatory tasks"},
                  {"text": "B1 row 4 gets priority", "binds_today": True, "why": "priority tasks"}],
      "events": [{"kind": "add_tasks", "zone": None, "targets": ["INV4"], "t_type": "now", "t_min": 0, "sigma": 0, "value": None,
                  "mandatory": True, "of": None},
                 {"kind": "add_tasks", "zone": None, "targets": ["B1-R4"], "t_type": "now", "t_min": 0, "sigma": 0, "value": None,
                  "mandatory": False, "of": None}],
      "ask_back": None, "readback": "Strings on INV4 must be cleaned today; B1 row 4 has priority."}),
    ("Leave that one out.",
     {"clauses": [{"text": "Leave that one out", "binds_today": True, "why": "an order, but the target cannot be resolved"}],
      "events": [], "ask_back": "Which panel or row should be left out?", "readback": ""}),
    ("This morning's NW closure is off.",
     {"clauses": [{"text": "This morning's NW closure is off", "binds_today": True, "why": "retracts an earlier closure"}],
      "events": [{"kind": "retract", "zone": "NW", "targets": [], "t_type": "now", "t_min": 0, "sigma": 0, "value": None,
                  "mandatory": True, "of": "zone_close"}], "ask_back": None, "readback": "North-west closure cancelled, flyable again."}),
]


def _site_block(site):
    h, m = site["clock"].split(":")
    return f"""Site context (static):
- Zones: NW (north-west), NE (north-east), SW (south-west), SE (south-east)
- Blocks: B1..B{site['blocks']} (inverter k, "INVk", feeds block Bk); rows within a block: R1..R{site['rows_per_block']} (e.g. "block B3, row 1" -> "B3-R1")
- Site clock now: {site['clock']}  (a clock time HH:MM in the message -> t_min = HH*60+MM - ({int(h)}*60+{int(m)}); spoken times such as "half past nine" = 9:30, "a quarter to twelve" = 11:45; a working-day shift, so "one o'clock" is 13:00)
- Base water ration today: {site['base_water_L']} L; trips still allowed: {site['trips_left']}"""


FIELDS = """   kind: zone_close|zone_open|deadline|water_cap|trip_cap|add_tasks|retract
   zone: NW|NE|SW|SE|null ; targets: ["INV3", "B2-R3", ...] for add_tasks only (else [])
   t_type: now|clock|duration|fuzzy ; t_min: minutes from the site clock until the effect (0 for now)
   sigma: 1 if the timing is uncertain (about / approximately / give or take / to be confirmed) else 0
   value: deadline -> same as t_min; water_cap -> litres (do the arithmetic: four cans of seven litres -> 28); trip_cap -> remaining trips; else null
   mandatory: add_tasks only (must / required / no matter what -> true; priority / when convenient -> false)
   of: retract only, the kind of the cancelled instruction"""

RULES = """   "cancel / is off / called off / scrapped" about an earlier instruction -> retract (or zone_open when a closure is lifted);
   a closure that also gives a reopening time -> two events (zone_close then zone_open); "all stop / return immediately" -> deadline t_min 0;
   a wind or weather warning means the aircraft has to have landed before it arrives -> deadline;
   number words must be converted; never invent zones, numbers or times that are not stated."""


def build_prompt(text, site):
    ex = "\n\n".join(f"Message: {m}\nAnswer: {json.dumps(a, ensure_ascii=False)}" for m, a in EXAMPLES)
    return f"""Convert the dispatcher's in-flight message (English, informal, possibly a voice transcript) into typed events.

{_site_block(site)}

Procedure (do it inside the JSON, no other text):
1. "clauses": split the message into clauses; for EACH clause say whether it binds today's flight from now on and why.
   Past events, chit-chat, questions, negations ("not affected", "false alarm", "nothing changes") and vague remarks without a number produce no event.
   A correction ("no wait", "correction", "I mean", "change that to") means the FINAL statement wins; the corrected clause does not bind.
2. "events": one event per binding clause (a message may hold several).  Fields:
{FIELDS}
   Rules:
{RULES}
3. "ask_back": null, or ONE short English question if the message orders something but the zone/target cannot be resolved (then events = []).
4. "readback": one-sentence English read-back of what was understood.

Worked examples (same site, other messages):

{ex}

Message: {text}
Answer:"""
