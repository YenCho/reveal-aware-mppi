"""Stage 1 map survey: lane counts and ramp locations on Town12 / Town13.

Design doc ("What data?"): "In Stage 1 we check the lane count and ramp
positions from each map's OpenDRIVE and use only road segments that fit each
family." This script reads the .xodr directly (no simulator) and writes

  results/map_survey_<Town>.json  highway roads, junction flows, H1 stretches,
                                  merge (H2a) / diverge (H2b) candidates,
                                  a straight spawn for calibration
  results/map_survey_<Town>.png   overview plot in CARLA coordinates

Usage (repo root):
  python -I experiments/stage1/map_survey.py data/carla_maps/Town12.xodr [...]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xodr  # noqa: E402

HIGHWAY_KMH = 100.0       # Town12/13 motorways are signed 120 km/h; town roads <= 65
TAPER_W = 0.5             # lane narrower than this at one end of a section = taper
CALIB_LEN = 350.0         # straight length needed for one calibration trial
MAX_TURN_DEG = 2.0        # same limit as calibrate.MAX_HEADING_CHANGE_DEG
OUT = Path(__file__).resolve().parent / "results"


def driving_ids(sec: xodr.LaneSection, side: int) -> list[int]:
    """Driving lane ids on one side (side=-1 right, +1 left), inner to outer."""
    ids = [i for i, l in sec.lanes.items() if l.type == "driving" and (i > 0) == (side > 0)]
    return sorted(ids, key=abs)


_HW_CACHE: dict[int, bool] = {}


def is_hw(r: xodr.Road | None) -> bool:
    """Highway road: signed >= 100 km/h, or built like one (no sidewalk/parking/
    bike lane, has a shoulder, >= 3 driving lanes in one direction).

    The structural rule is needed because Town13 signs most of its motorway
    40 mph in the .xodr; on Town12 the two rules agree on 17.7 km."""
    if r is None:
        return False
    if r.id not in _HW_CACHE:
        types = {l.type for s in r.sections for l in s.lanes.values()}
        n = max(max(len(driving_ids(s, -1)), len(driving_ids(s, 1))) for s in r.sections)
        struct = not (types & {"sidewalk", "parking", "biking"}) and "shoulder" in types and n >= 3
        signed = r.speed_kmh is not None and r.speed_kmh >= HIGHWAY_KMH
        _HW_CACHE[r.id] = struct or signed
    return _HW_CACHE[r.id]


def road_summary(r: xodr.Road) -> dict:
    secs = []
    for sec in r.sections:
        ln = sec.end - sec.s
        entry = {"s": round(sec.s, 1), "len": round(ln, 1)}
        for side, name in ((-1, "right"), (1, "left")):
            ids = driving_ids(sec, side)
            if not ids:
                continue
            tapers = []
            for i in ids:
                w0, w1 = sec.lanes[i].width(0.0), sec.lanes[i].width(ln)
                if min(w0, w1) < TAPER_W <= max(w0, w1):
                    tapers.append({"lane": i, "w_start": round(w0, 2), "w_end": round(w1, 2)})
            entry[name] = {"n": len(ids), "widths": [round(sec.lanes[i].width(ln / 2), 2) for i in ids]}
            if tapers:
                entry[name]["tapers"] = tapers
        secs.append(entry)
    k = r.max_abs_curvature()
    return {"id": r.id, "length": round(r.length, 1), "speed_kmh": r.speed_kmh,
            "min_radius_m": None if k == 0 else round(1 / k, 0), "sections": secs}


def flows(roads, juncs):
    """Driving-lane flows through each junction: (from_road, to_road, n_lanes)."""
    out = defaultdict(lambda: defaultdict(int))
    for j in juncs.values():
        seen = set()
        for c in j.connections:
            cr = roads.get(c.connecting)
            if cr is None or cr.id in seen:
                continue
            seen.add(cr.id)
            if cr.pred is None or cr.succ is None or cr.pred[0] != "road" or cr.succ[0] != "road":
                continue
            sec = cr.sections[0]
            n_fwd = len(driving_ids(sec, -1))   # right lanes flow pred -> succ
            n_rev = len(driving_ids(sec, +1))
            if n_fwd:
                out[j.id][(cr.pred[1], cr.succ[1])] += n_fwd
            if n_rev:
                out[j.id][(cr.succ[1], cr.pred[1])] += n_rev
    return out


def junction_xy(roads, j) -> tuple[float, float]:
    pts = []
    for c in j.connections:
        cr = roads.get(c.connecting)
        if cr is not None:
            pts.append(cr.pose(cr.length / 2)[:2])
    xs, ys = zip(*pts)
    return xodr.to_carla(sum(xs) / len(xs), sum(ys) / len(ys))


def classify(roads, juncs, fl):
    """Junctions touching a highway road: continue / merge / diverge."""
    res = []
    for jid, f in fl.items():
        involved = {a for a, _ in f} | {b for _, b in f}
        if not any(is_hw(roads.get(r)) for r in involved):
            continue
        into = defaultdict(set)   # to_road -> from_roads
        outof = defaultdict(set)  # from_road -> to_roads
        for (a, b), n in f.items():
            if a == b:
                continue
            into[b].add(a)
            outof[a].add(b)
        merges = [{"to": b, "from": sorted(a)} for b, a in into.items() if len(a) >= 2]
        diverges = [{"from": a, "to": sorted(b)} for a, b in outof.items() if len(b) >= 2]
        kind = ("merge" if merges and not diverges else "diverge" if diverges and not merges
                else "mixed" if merges else "continue")
        x, y = junction_xy(roads, juncs[jid])
        res.append({
            "junction": jid, "kind": kind, "carla_xy": [round(x, 1), round(y, 1)],
            "flows": [{"from": a, "to": b, "lanes": n,
                       "from_kmh": roads[a].speed_kmh if a in roads else None,
                       "to_kmh": roads[b].speed_kmh if b in roads else None}
                      for (a, b), n in sorted(f.items())],
            "merges": merges, "diverges": diverges,
        })
    return res


def travel_lanes(r: xodr.Road, at_end: bool) -> tuple[int, int]:
    """(side, n driving lanes) for a one-way highway road, at its start or end."""
    sec = r.sections[-1] if at_end else r.sections[0]
    nr, nl = len(driving_ids(sec, -1)), len(driving_ids(sec, 1))
    return (-1, nr) if nr >= nl else (1, nl)


def stretches(roads, fl):
    """Chain non-junction highway roads joined by 1-to-1 continue junctions.

    A stretch ends where the road enters a merge/diverge, a lane count change or
    a non-highway road. Returned with total length and min radius; H1 uses
    stretches whose lane count is constant (3 per the design doc)."""
    nxt = {}
    indeg = defaultdict(int)
    for jid, f in fl.items():
        outs = defaultdict(set)
        ins = defaultdict(set)
        for (a, b), _ in f.items():
            outs[a].add(b)
            ins[b].add(a)
        for a, bs in outs.items():
            if len(bs) == 1:
                b = next(iter(bs))
                if len(ins[b]) == 1 and is_hw(roads.get(a)) and is_hw(roads.get(b)):
                    nxt[a] = (jid, b)
                    indeg[b] += 1
    hw = [r for r in roads.values() if r.junction == -1 and is_hw(r)]
    out, used = [], set()
    for r in hw:
        if indeg[r.id]:
            continue
        chain, cur, total, kmax = [], r, 0.0, 0.0
        while cur is not None and cur.id not in used:
            used.add(cur.id)
            chain.append(cur.id)
            total += cur.length
            kmax = max(kmax, cur.max_abs_curvature())
            step = nxt.get(cur.id)
            if step is None:
                break
            _, b = step
            cur = roads.get(b)   # length inside the junction is not counted (conservative)
        lanes = sorted({n for rid in chain if roads[rid].junction == -1
                        for sec in roads[rid].sections
                        for n in [max(len(driving_ids(sec, -1)), len(driving_ids(sec, 1)))]})
        out.append({"roads": chain, "length_m": round(total, 0),
                    "min_radius_m": None if kmax == 0 else round(1 / kmax, 0),
                    "driving_lanes": lanes})
    return sorted(out, key=lambda d: -d["length_m"])


def calib_spawn(roads):
    """Straightest CALIB_LEN window on a highway road, inside one lane section
    with >= 3 driving lanes on the travel side; spawn in a middle lane at the
    window's entry. Ranked by the max heading change over the window (the same
    quantity calibrate.py checks in CARLA, limit MAX_TURN_DEG)."""
    best = None
    for r in roads.values():
        if r.junction != -1 or not is_hw(r):
            continue
        for sec in r.sections:
            if sec.end - sec.s < CALIB_LEN + 10.0:
                continue
            for side in (-1, 1):
                ids = driving_ids(sec, side)
                if len(ids) < 3:
                    continue
                s0 = sec.s + 5.0
                while s0 + CALIB_LEN <= sec.end - 5.0:
                    h0 = r.pose(s0)[2]
                    turn = max(abs(math.degrees((r.pose(s0 + d)[2] - h0 + math.pi) % (2 * math.pi) - math.pi))
                               for d in range(0, int(CALIB_LEN) + 1, 10))
                    if best is None or turn < best[0]:
                        best = (turn, r, sec, side, ids, s0)
                    s0 += 25.0
    if best is None:
        return None
    turn, r, sec, side, ids, s0 = best
    lane = ids[len(ids) // 2]
    s = s0 if side < 0 else s0 + CALIB_LEN     # right lanes drive +s, left lanes -s
    x, y = xodr.to_carla(*r.lane_xy(lane, s))
    return {"road_id": r.id, "lane_id": lane, "s": round(s, 2), "road_length_m": round(r.length, 1),
            "driving_lanes": len(ids), "carla_xy": [round(x, 1), round(y, 1)],
            "window_m": CALIB_LEN, "max_turn_deg": round(turn, 2), "ok": turn <= MAX_TURN_DEG,
            "note": "calibrate.py re-checks the heading change on CARLA waypoints"}


def plot(roads, juncs_cls, path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 10))
    for r in roads.values():
        n = max(2, int(r.length / 20))
        pts = [xodr.to_carla(*r.pose(r.length * i / n)[:2]) for i in range(n + 1)]
        xs, ys = zip(*pts)
        if is_hw(r):
            side, nl = travel_lanes(r, False)
            col = {2: "tab:orange", 3: "tab:blue", 4: "tab:purple"}.get(nl, "black")
            ax.plot(xs, ys, color=col, lw=1.6)
        else:
            ax.plot(xs, ys, color="0.85", lw=0.4)
    mk = {"merge": ("^", "tab:green"), "diverge": ("v", "tab:red"), "mixed": ("D", "k")}
    for j in juncs_cls:
        if j["kind"] in mk:
            m, c = mk[j["kind"]]
            ax.plot(*j["carla_xy"], m, color=c, ms=7)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color="tab:orange", label="highway, 2 lanes"),
                       Line2D([], [], color="tab:blue", label="highway, 3 lanes"),
                       Line2D([], [], color="tab:purple", label="highway, 4 lanes"),
                       Line2D([], [], marker="^", ls="", color="tab:green", label="merge (H2a)"),
                       Line2D([], [], marker="v", ls="", color="tab:red", label="diverge (H2b)"),
                       Line2D([], [], marker="D", ls="", color="k", label="mixed")], loc="best")
    ax.set_aspect("equal")
    ax.set_title(f"{title}: highway lanes and ramps (CARLA x, y [m])")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xodr", nargs="+", type=Path)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    for p in args.xodr:
        town = p.stem
        _HW_CACHE.clear()   # keyed by road id, which repeats across maps
        roads, juncs = xodr.load(p)
        fl = flows(roads, juncs)
        jc = classify(roads, juncs, fl)
        st = stretches(roads, fl)
        hw_roads = [r for r in roads.values() if is_hw(r) and r.junction == -1]
        lane_hist = defaultdict(float)
        for r in hw_roads:
            for sec in r.sections:
                lane_hist[max(len(driving_ids(sec, -1)), len(driving_ids(sec, 1)))] += sec.end - sec.s
        tapers = [rs for rs in map(road_summary, hw_roads)
                  if any("tapers" in sec.get(side, {}) for sec in rs["sections"] for side in ("left", "right"))]
        summary = {
            "map": town,
            "n_roads": len(roads), "n_junctions": len(juncs),
            "highway_roads": len(hw_roads),
            "highway_km_by_driving_lanes": {str(k): round(v / 1000, 2) for k, v in sorted(lane_hist.items())},
            "junction_kinds": {k: sum(1 for j in jc if j["kind"] == k)
                               for k in ("continue", "merge", "diverge", "mixed")},
            "longest_stretches": st[:15],
            "calibration_spawn": calib_spawn(roads),
        }
        doc = {**summary, "junctions": jc, "taper_roads": tapers,
               "highway_roads_detail": [road_summary(r) for r in hw_roads]}
        (OUT / f"map_survey_{town}.json").write_text(json.dumps(doc, indent=1))
        plot(roads, jc, OUT / f"map_survey_{town}.png", town)
        print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
