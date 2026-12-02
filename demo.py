"""演示：一座中型电站、一条飞行中消息，用 RRS 跑出一个结果点。"""
import argparse

from flycleaner.instance import make_instance
from flycleaner.plan import ConstraintSet, StartState, evaluate
from flycleaner.solvers import alns_plan
from flycleaner.inflight import events as E
from flycleaner.inflight.rrs import RRSPolicy
from flycleaner.inflight.simulator import simulate
from flycleaner.language import interface as L


def progress_at(inst, plan0, cs0, t):
    trace = simulate(inst, plan0, [], RRSPolicy(), cs0=cs0, log=True)["trace"]
    water = sum(inst.w[x[1]] for x in trace if x[0] == "serve" and x[2] <= t)
    trips = sum(1 for x in trace if x[0] == "takeoff" and x[1] <= t)
    return water, max(1, trips)


def main():
    ap = argparse.ArgumentParser(description="One in-flight message handled by RRS on one PV plant.")
    ap.add_argument("--scale", default="M", choices=["S", "M", "L"], help="plant size")
    ap.add_argument("--seed", type=int, default=15, help="plant seed")
    ap.add_argument("--time", type=float, default=517.5, help="arrival time of the message (s)")
    ap.add_argument("--message", default=None, help="dispatcher message in English, parsed by the LLM")
    ap.add_argument("--confirm", type=float, default=30.0, help="delay of the read-back confirmation (s)")
    ap.add_argument("--kappa", type=float, default=1.0, help="slow-down factor of the on-board computer")
    args = ap.parse_args()

    inst = make_instance(args.scale, args.seed)
    zone = max(inst.zones, key=lambda z: sum(inst.dP[i] for i in inst.zones[z]))
    cs0 = ConstraintSet.from_instance(inst)
    cs0.forbidden |= set(inst.zones[zone])
    cs0.rects.append(inst.zone_rects[zone])
    T, t_msg = cs0.T_end, args.time
    st0 = StartState.initial()
    plan0, _ = alns_plan(inst, cs0, st0, set(inst.candidates), seed=0)
    v0 = evaluate(plan0, inst, cs0, st0)["value"]
    print(f"plant {inst.name}: {len(inst.panels)} units, {len(inst.candidates)} to clean, shift {T:.0f} s, "
          f"zone {zone} closed at take-off")
    print(f"pre-shift plan: {len(plan0.trips)} trips, {len(plan0.panels())} units, {v0 / 1000:.1f} kW")

    if args.message is None:
        events = [E.zone_open(inst, zone, t_msg)]
        print(f"message at {t_msg:.1f} s: zone {zone} reopens")
    else:
        water, trips = progress_at(inst, plan0, cs0, t_msg)
        parsed = L.parse_message(args.message, L.site_context(inst))
        print(f"message at {t_msg:.1f} s: {args.message}")
        print(f"  parsed in {parsed['latency_s']:.2f} s: " +
              ("; ".join(f"{e['kind']} {e['zone'] or ''} {e['targets'] or ''}".strip() for e in parsed["events"]) or "no event"))
        print(f"  read-back: {parsed['readback']}")
        if parsed["ask_back"]:
            print(f"  ask-back: {parsed['ask_back']} (nothing is changed until the dispatcher answers)")
        now, pending = L.adopt(L.to_events(inst, parsed, t_msg, T, water, trips), parsed["ask_back"])
        events = now + L.confirm(pending, t_msg + args.confirm)
        print(f"  adopted at once: {[e.id for e in now]}; after confirmation (+{args.confirm:.0f} s): {[e.id for e in pending]}")

    r = simulate(inst, plan0, events, RRSPolicy(lam=1.5), cs0=cs0, hardware_factor=args.kappa)
    for d in r["decisions"]:
        line = (f"decision at {d['t']:.1f} s (lead {d['lead_s']:.1f} s): repair {d['wall_ms']:.0f} ms -> "
                f"{d['repair_value'] / 1000:.1f} kW, certified gap {100 * d['gap']:.1f} %")
        if d["escalated"]:
            line += f", refined for {d['solve_s']:.2f} s, hand-over: {d['handover']}"
        print(line)
    print(f"result: {r['value'] / 1000:.2f} kW recovered, {len(r['served'])} units, {r['trips']} trips, "
          f"hover {r['hover_air_s']:.2f} s, ground wait {r['hover_ground_s']:.2f} s, computing {r['solve_s']:.2f} s, "
          f"late return: {r['late_return']}, mandatory units missed: {r['mandatory_missed']}")


if __name__ == "__main__":
    main()
