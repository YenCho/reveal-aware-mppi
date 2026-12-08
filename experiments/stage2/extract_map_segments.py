"""Extract verified Stage 2 OpenDRIVE segments and unambiguous allowed_road_ids for Town12 and Town13.

Reads ``data/carla_maps/Town1{2,3}.xodr`` via ``experiments/stage1/xodr.py`` and writes
``configs/stage2_map_segments.json`` so ``build_stage2_catalogs`` has exact driving
``lane_id``s, forward-travel ``[s_min, s_max]`` windows, and junction ``allowed_road_ids``
without requiring the raw CARLA ``.xodr`` assets at test time.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "experiments" / "stage1"))
import map_survey as ms  # noqa: E402
import xodr  # noqa: E402


def _forward_next_road_lane(roads: dict[int, xodr.Road], juncs: dict[int, xodr.Junction], road_id: int, lane_id: int, preferred_target_road: int | None = None) -> list[int]:
    """Trace up to 4 downstream road IDs (including junction connecting roads) along one lane."""
    chain = [road_id]
    cur_r = roads.get(road_id)
    cur_l = lane_id
    for _ in range(4):
        if cur_r is None:
            break
        # Right lanes (lane_id < 0) exit at road.succ; left lanes (lane_id > 0) exit at road.pred
        exit_link = cur_r.succ if cur_l < 0 else cur_r.pred
        if exit_link is None:
            break
        etype, eid, cpoint = exit_link
        if etype == "road":
            nxt_r = roads.get(eid)
            if nxt_r is None or nxt_r.id in chain:
                break
            sec_out = cur_r.sections[-1] if cur_l < 0 else cur_r.sections[0]
            ln_obj = sec_out.lanes.get(cur_l)
            nxt_l = (ln_obj.succ if cur_l < 0 else ln_obj.pred) if ln_obj else None
            if nxt_l is None:
                break
            chain.append(nxt_r.id)
            cur_r, cur_l = nxt_r, nxt_l
        elif etype == "junction":
            j = juncs.get(eid)
            if j is None:
                break
            candidates = []
            for conn in j.connections:
                if conn.incoming != cur_r.id:
                    continue
                cr = roads.get(conn.connecting)
                if cr is None:
                    continue
                for fl, tl in conn.lane_links:
                    if fl == cur_l:
                        # Determine where connecting road leads
                        out_link = cr.succ if tl < 0 else cr.pred
                        dest_rid = out_link[1] if (out_link and out_link[0] == "road") else None
                        candidates.append((cr, tl, dest_rid))
            if not candidates:
                break
            chosen = None
            if preferred_target_road is not None:
                for cand in candidates:
                    if cand[2] == preferred_target_road:
                        chosen = cand
                        break
            if chosen is None:
                chosen = candidates[0]
            cr, tl, dest_rid = chosen
            if cr.id not in chain:
                chain.append(cr.id)
            if dest_rid is None or dest_rid in chain:
                break
            dest_r = roads.get(dest_rid)
            if dest_r is None:
                break
            sec_cr = cr.sections[-1] if tl < 0 else cr.sections[0]
            ln_cr = sec_cr.lanes.get(tl)
            dest_l = (ln_cr.succ if tl < 0 else ln_cr.pred) if ln_cr else None
            chain.append(dest_rid)
            if dest_l is None:
                break
            cur_r, cur_l = dest_r, dest_l
            preferred_target_road = None
        else:
            break
    return chain


def _trace_upstream_long(roads, juncs, fl, rid: int, min_len: float = 55.0) -> xodr.Road | None:
    visited = set()
    cur = roads.get(rid)
    while cur is not None and cur.length < min_len and cur.id not in visited:
        visited.add(cur.id)
        preds = [
            r.id for r in roads.values()
            if r.junction == -1 and (
                (r.succ and r.succ[0] == "road" and r.succ[1] == cur.id)
                or (r.pred and r.pred[0] == "road" and r.pred[1] == cur.id)
            )
        ]
        if not preds:
            for _jid, f in fl.items():
                ins = [a for (a, b) in f if b == cur.id and a != b]
                if len(ins) == 1:
                    preds = ins
                    break
        if len(preds) == 1 and roads[preds[0]].length > cur.length:
            cur = roads[preds[0]]
        else:
            break
    return cur


def _usable_window(sec: xodr.LaneSection, lane_id: int, min_forward_m: float, min_width_m: float = 3.2):
    """Return (s_spawn_min, s_spawn_max) where lane stays >= min_width_m and has min_forward_m ahead."""
    ln = sec.lanes[lane_id]
    sec_len = sec.end - sec.s
    if sec_len < min_forward_m + 10.0:
        return None
    # Verify width across section
    samples = [i * 5.0 for i in range(int(sec_len // 5.0) + 1)] + [sec_len]
    good = [ds for ds in samples if ln.width(ds) >= min_width_m]
    if not good:
        return None
    ds_lo, ds_hi = min(good), max(good)
    if ds_hi - ds_lo < min_forward_m + 6.0:
        return None
    if lane_id < 0:
        # Drives +s: spawn in [s + ds_lo + 3, s + ds_hi - min_forward_m]
        s_min = sec.s + ds_lo + 3.0
        s_max = sec.s + ds_hi - min_forward_m
    else:
        # Drives -s: spawn in [s + ds_lo + min_forward_m, s + ds_hi - 3]
        s_min = sec.s + ds_lo + min_forward_m
        s_max = sec.s + ds_hi - 3.0
    if s_max <= s_min + 1.0:
        return None
    return round(s_min, 2), round(s_max, 2)


def extract_for_town(xodr_path: Path) -> dict:
    town = xodr_path.stem
    ms._HW_CACHE.clear()
    roads, juncs = xodr.load(xodr_path)
    fl = ms.flows(roads, juncs)
    jc = ms.classify(roads, juncs, fl)

    h1_list = []
    for r in sorted(roads.values(), key=lambda x: x.id):
        if r.junction != -1 or not ms.is_hw(r):
            continue
        for sec in r.sections:
            for side in (-1, 1):
                ids = ms.driving_ids(sec, side)
                if len(ids) != 3:
                    continue
                mid_lane = ids[1]
                # Ensure all 3 lanes are standard ~3.5 m driving lanes
                if any(sec.lanes[i].width((sec.end - sec.s) / 2.0) < 3.2 for i in ids):
                    continue
                win = _usable_window(sec, mid_lane, min_forward_m=150.0)
                if win is None:
                    continue
                allowed = _forward_next_road_lane(roads, juncs, r.id, mid_lane)
                h1_list.append({
                    "road_id": r.id,
                    "middle_lane_id": mid_lane,
                    "lane_ids": ids,
                    "s_min": win[0],
                    "s_max": win[1],
                    "section_len": round(sec.end - sec.s, 1),
                    "allowed_road_ids": allowed,
                })

    h2a_list = []
    for j in jc:
        for m in j["merges"]:
            to_r = int(m["to"])
            fin = [f for f in j["flows"] if int(f["to"]) == to_r and int(f["from"]) in m["from"]]
            ramps = [f for f in fin if int(f["lanes"]) in (1, 2)]
            mains = [f for f in fin if int(f["lanes"]) >= 3]
            if not (ramps and mains):
                continue
            rr = _trace_upstream_long(roads, juncs, fl, int(ramps[0]["from"]), min_len=55.0)
            if rr is None:
                continue
            kmax = rr.max_abs_curvature()
            if kmax > 1.0 / 150.0:
                continue
            sec = rr.sections[-1]
            r_ids, l_ids = ms.driving_ids(sec, -1), ms.driving_ids(sec, 1)
            ids = r_ids if len(r_ids) >= len(l_ids) else l_ids
            if not ids:
                continue
            lid = ids[0]
            win = _usable_window(sec, lid, min_forward_m=30.0, min_width_m=3.0)
            if win is None:
                continue
            # Spawn near the merge approach (25-85 m before the junction exit of this road)
            if lid < 0:
                s_lo = max(win[0], sec.end - 85.0)
                s_hi = min(win[1], sec.end - 25.0)
            else:
                s_lo = max(win[0], sec.s + 25.0)
                s_hi = min(win[1], sec.s + 85.0)
            if s_hi <= s_lo + 1.0:
                s_lo, s_hi = win
            allowed = _forward_next_road_lane(roads, juncs, rr.id, lid, preferred_target_road=to_r)
            if to_r not in allowed:
                continue
            h2a_list.append({
                "junction_id": int(j["junction"]),
                "road_id": rr.id,
                "lane_id": lid,
                "s_min": round(s_lo, 2),
                "s_max": round(s_hi, 2),
                "section_len": round(sec.end - sec.s, 1),
                "driving_lanes": int(ramps[0]["lanes"]) + int(mains[0]["lanes"]),
                "target_road_id": to_r,
                "allowed_road_ids": allowed,
            })

    h2b_list = []
    for j in jc:
        for d in j["diverges"]:
            fr_r = int(d["from"])
            fout = [f for f in j["flows"] if int(f["from"]) == fr_r and int(f["to"]) in d["to"]]
            ramps = [f for f in fout if int(f["lanes"]) in (1, 2)]
            mains = [f for f in fout if int(f["lanes"]) >= 3]
            if not (ramps and mains):
                continue
            rr = _trace_upstream_long(roads, juncs, fl, fr_r, min_len=80.0)
            if rr is None:
                continue
            kmax = rr.max_abs_curvature()
            if kmax > 1.0 / 150.0:
                continue
            sec = rr.sections[-1]
            r_ids, l_ids = ms.driving_ids(sec, -1), ms.driving_ids(sec, 1)
            ids = r_ids if len(r_ids) >= len(l_ids) else l_ids
            if not ids:
                continue
            lid = ids[-1]
            win = _usable_window(sec, lid, min_forward_m=45.0, min_width_m=3.2)
            if win is None:
                continue
            # Spawn 45-100 m before the diverge junction so the ego reaches the exit decision point
            if lid < 0:
                s_lo = max(win[0], sec.end - 100.0)
                s_hi = min(win[1], sec.end - 45.0)
            else:
                s_lo = max(win[0], sec.s + 45.0)
                s_hi = min(win[1], sec.s + 100.0)
            if s_hi <= s_lo + 1.0:
                s_lo, s_hi = win
            ramp_to = int(ramps[0]["to"])
            main_to = int(mains[0]["to"])
            allowed_exit = _forward_next_road_lane(roads, juncs, rr.id, lid, preferred_target_road=ramp_to)
            allowed_main = _forward_next_road_lane(roads, juncs, rr.id, ids[0], preferred_target_road=main_to)
            if ramp_to not in allowed_exit:
                allowed_exit = _forward_next_road_lane(roads, juncs, rr.id, lid, preferred_target_road=None)
            if ramp_to not in allowed_exit and main_to not in allowed_main:
                continue
            h2b_list.append({
                "junction_id": int(j["junction"]),
                "road_id": rr.id,
                "lane_id": lid,
                "s_min": round(s_lo, 2),
                "s_max": round(s_hi, 2),
                "section_len": round(sec.end - sec.s, 1),
                "driving_lanes": len(ids),
                "target_road_id": ramp_to,
                "abandon_mainline_road_id": main_to,
                "allowed_road_ids": allowed_exit if ramp_to in allowed_exit else allowed_main,
            })

    return {"town": town, "H1": h1_list, "H2a": h2a_list, "H2b": h2b_list}


def main() -> None:
    out = {}
    for town in ("Town12", "Town13"):
        res = extract_for_town(PROJECT / "data" / "carla_maps" / f"{town}.xodr")
        out[town] = res
        print(f"{town}: H1={len(res['H1'])}, H2a={len(res['H2a'])}, H2b={len(res['H2b'])}")
    dest = PROJECT / "configs" / "stage2_map_segments.json"
    dest.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("Wrote", dest)


if __name__ == "__main__":
    main()
