"""电站算例：生成清洗单元、污渍类别、可恢复功率和分区，并标定当班预算。"""
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

from . import config as C
from .geometry import bounding_rect
from .plan import ConstraintSet, StartState, evaluate, end_id
from .solvers.greedy import greedy_plan


@dataclass
class Panel:
    id: int
    x: float
    y: float
    type: str
    coverage: float
    s: float
    w: float
    dP: float
    zone: str
    block: int
    string: str


@dataclass
class Instance:
    name: str
    scale: str
    seed: int
    panels: list
    candidates: list
    depot: tuple
    params: dict
    zones: dict = field(default_factory=dict)
    zone_rects: dict = field(default_factory=dict)
    strings: dict = field(default_factory=dict)
    blocks: dict = field(default_factory=dict)

    def __post_init__(self):
        self._by_id = {p.id: p for p in self.panels}
        self.coords = {0: self.depot}
        half = 0.5 * float(self.params["unit_len"])
        for p in self.panels:
            self.coords[p.id] = (p.x, p.y)
            self.coords[end_id(p.id, "L")] = (p.x - half, p.y)
            self.coords[end_id(p.id, "R")] = (p.x + half, p.y)
        self.s = {p.id: p.s for p in self.panels}
        self.w = {p.id: p.w for p in self.panels}
        self.dP = {p.id: p.dP for p in self.panels}

    def panel(self, i):
        return self._by_id[i]


def _trunc_lognormal_ppf(u, median, sigma, lo, hi):
    mu = math.log(median)
    a = norm.cdf((math.log(lo) - mu) / sigma)
    b = norm.cdf((math.log(hi) - mu) / sigma)
    return math.exp(mu + sigma * norm.ppf(a + u * (b - a)))


def sample_loss(rng, soil_type):
    return _trunc_lognormal_ppf(rng.random(), C.LOSS_MEDIAN[soil_type], C.LOSS_SIGMA, C.LOSS_LO, C.LOSS_HI)


def make_instance(scale, seed, calibrate=True, target=C.CALIB_TARGET):
    n_mod = C.UNIT_MODULES
    tau_0 = C.UAV["tau_0"]
    rows, cols = C.SCALES[scale]
    brow, bcol = C.BLOCKS[scale]
    rng = np.random.default_rng(seed)
    rng_dp = np.random.default_rng(C.DP_RNG_OFFSET + seed)
    rpb, cpb = rows // brow, cols // bcol
    dx, dy = C.PITCH
    unit_area = n_mod * C.MODULE_AREA
    panels, pid = [], 0
    for r in range(rows):
        for c in range(cols):
            pid += 1
            bx, by = (c // cpb) * C.GAP, (r // rpb) * C.GAP
            x, y = c * dx + bx, r * dy + by
            t = C.TYPES[int(rng.choice(4, p=C.TYPE_P))]
            block = (r // rpb) * bcol + (c // cpb) + 1
            string = f"B{block}-R{(r % rpb) + 1}"
            if t == "clean":
                cov = s = w = dP = 0.0
            else:
                cov = float(rng.uniform(0.1, 0.9))
                w = C.DOSE[t] * unit_area
                s = tau_0 + w / C.Q_SPRAY
                dP = sample_loss(rng_dp, t) * n_mod * C.MODULE_P
            panels.append(Panel(pid, round(x, 3), round(y, 3), t, round(cov, 4), round(s, 4),
                                round(w, 4), round(dP, 3), "", block, string))
    candidates = [p.id for p in panels if p.type != "clean" and p.dP >= C.CAND_LOSS * n_mod * C.MODULE_P]
    depot = (round(max(p.x for p in panels) / 2.0, 3), -8.0)
    params = dict(C.UAV)
    params.update({"T_shift": float("inf"), "W_day": float("inf"), "K_max": 10 ** 6,
                   "unit_len": round(n_mod * C.MODULE_W, 3), "pitch_x": float(dx)})
    inst = Instance(f"{scale}_{seed}", scale, seed, panels, candidates, depot, params)
    _assign_zones(inst)
    if calibrate:
        calibrate_budgets(inst, target)
    return inst


def _assign_zones(inst):
    cand = [inst.panel(i) for i in inst.candidates]
    xs = sorted(p.x for p in cand)
    ys = sorted(p.y for p in cand)
    mx, my = xs[len(xs) // 2], ys[len(ys) // 2]
    zones = {z: set() for z in C.ZONES}
    for p in cand:
        z = ("N" if p.y >= my else "S") + ("W" if p.x < mx else "E")
        p.zone = z
        zones[z].add(p.id)
    inst.zones = zones
    inst.zone_rects = {z: bounding_rect([(inst.panel(i).x, inst.panel(i).y) for i in ids], 1.5)
                       for z, ids in zones.items() if ids}
    inst.strings, inst.blocks = {}, {}
    for p in cand:
        inst.strings.setdefault(p.string, set()).add(p.id)
        inst.blocks.setdefault(p.block, set()).add(p.id)


def calibrate_budgets(inst, target=C.CALIB_TARGET):
    cs_inf = ConstraintSet.unbounded(inst)
    st0 = StartState.initial()
    all_plan, _ = greedy_plan(inst, cs_inf, st0, set(inst.candidates))
    r_all = evaluate(all_plan, inst, cs_inf, st0)
    T_all, W_all, K_all = r_all["mission_time"], r_all["water"], r_all["trips"]
    inst.params["W_day"] = round(0.85 * W_all, 3)
    inst.params["K_max"] = max(1, K_all)
    lo, hi, best = 0.15, 1.0, None
    for _ in range(22):
        f = 0.5 * (lo + hi)
        inst.params["T_shift"] = round(f * T_all, 3)
        cs = ConstraintSet.from_instance(inst)
        plan, _ = greedy_plan(inst, cs, st0, set(inst.candidates))
        ratio = evaluate(plan, inst, cs, st0)["cleaned"] / len(inst.candidates)
        if best is None or abs(ratio - target) < abs(best[1] - target):
            best = (f, ratio)
        if ratio < target:
            lo = f
        else:
            hi = f
    inst.params["T_shift"] = round(best[0] * T_all, 3)
