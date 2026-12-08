"""Readers for highD and exiD recordings. Yield one track at a time.

Each yielded dict has: rec (str), track (int), cls (str), pos (T,2) centre [m],
vel (T,2) [m/s], frames (T,), plus dataset-specific fields used for grouping.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

HIGHD_FPS = 25.0
EXID_FPS = 25.0
VRU_CLASSES = {"pedestrian", "bicycle"}
DATA = Path("data")   # set by the caller


def highd_recordings(root: Path):
    return sorted(root.glob("**/[0-9][0-9]_tracks.csv"))


def highd_recordings_csv():
    return highd_recordings(DATA / "highD")


def highd_tracks(tracks_csv: Path):
    rec = tracks_csv.name[:2]
    meta = pd.read_csv(tracks_csv.with_name(f"{rec}_tracksMeta.csv")).set_index("id")
    cols = ["frame", "id", "x", "y", "width", "height", "xVelocity", "yVelocity",
            "dhw", "thw", "laneId", "precedingId"]
    df = pd.read_csv(tracks_csv, usecols=cols)
    # highD x, y are the upper-left corner of the bounding box (width = length along x).
    df["cx"] = df["x"] + df["width"] / 2
    df["cy"] = df["y"] + df["height"] / 2
    for tid, g in df.groupby("id", sort=True):
        g = g.sort_values("frame")
        m = meta.loc[tid]
        yield {
            "rec": f"highD_{rec}", "track": int(tid), "cls": str(m["class"]),
            "frames": g["frame"].to_numpy(),
            "pos": g[["cx", "cy"]].to_numpy(float),
            "vel": g[["xVelocity", "yVelocity"]].to_numpy(float),
            "lane": g["laneId"].to_numpy(),
            "dhw": g["dhw"].to_numpy(float), "thw": g["thw"].to_numpy(float),
            "lane_changes": int(m["numLaneChanges"]),
            "direction": int(m["drivingDirection"]),
        }


def exid_recordings(root: Path):
    return sorted(root.glob("**/[0-9][0-9]_tracks.csv"))


def _first_lanelet_int(val) -> int:
    if pd.isna(val):
        return -1
    if isinstance(val, (int, float, np.integer, np.floating)):
        return int(val)
    s = str(val).split(";")[0].strip()
    return int(float(s)) if s and s != "nan" else -1


def _parse_lanelet_col(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.fillna(-1).astype(int)
    return s.map(_first_lanelet_int).astype(int)


@lru_cache(maxsize=16)
def exid_location_map(exid_root: str, location_id: int) -> dict:
    """Parse Lanelet2 .osm for `location_id` into role sets and longitudinal chains."""
    root = Path(exid_root)
    matches = sorted((root / "maps" / "lanelet2").glob(f"{location_id}_*/*.osm"))
    if not matches:
        raise FileNotFoundError(f"No Lanelet2 map for location {location_id} under {root}")
    tree = ET.parse(matches[0]).getroot()
    ways = {
        w.attrib["id"]: [nd.attrib["ref"] for nd in w.findall("nd")]
        for w in tree.findall("way")
    }
    lls = {}
    for rel in tree.findall("relation"):
        tags = {t.attrib["k"]: t.attrib["v"] for t in rel.findall("tag")}
        if tags.get("type") != "lanelet" or tags.get("subtype") != "highway":
            continue
        mems = {m.attrib["role"]: m.attrib["ref"] for m in rel.findall("member") if m.attrib["type"] == "way"}
        lw, rw = ways[mems["left"]], ways[mems["right"]]
        lid = int(rel.attrib["id"])
        onr = tags.get("onramp") == "yes"
        offr = tags.get("offramp") == "yes"
        inter = tags.get("interchange") == "yes"
        role = "interchange" if inter else ("onramp" if onr else ("offramp" if offr else "mainline"))
        lls[lid] = {
            "role": role,
            "left_way": mems["left"],
            "right_way": mems["right"],
            "start": (lw[0], rw[0]),
            "end": (lw[-1], rw[-1]),
        }

    on_ramp = {k for k, v in lls.items() if v["role"] in ("onramp", "interchange")}
    off_ramp = {k for k, v in lls.items() if v["role"] in ("offramp", "interchange")}
    strict_on_ramp = {k for k, v in lls.items() if v["role"] == "onramp"}
    strict_off_ramp = {k for k, v in lls.items() if v["role"] == "offramp"}
    mainline = {k for k, v in lls.items() if v["role"] == "mainline"}

    on_left = {lls[k]["left_way"] for k in on_ramp}
    off_left = {lls[k]["left_way"] for k in off_ramp}
    adj_main_on = {k for k in mainline if lls[k]["right_way"] in on_left}
    adj_main_off = {k for k in mainline if lls[k]["right_way"] in off_left}

    # Build 1-to-1 longitudinal lane chains within the same role for flow-speed grouping
    by_start: dict[tuple[str, str, str], list[int]] = {}
    by_end: dict[tuple[str, str, str], list[int]] = {}
    for k, v in lls.items():
        by_start.setdefault((v["role"], *v["start"]), []).append(k)
        by_end.setdefault((v["role"], *v["end"]), []).append(k)

    pred_1to1: dict[int, int] = {}
    succ_1to1: dict[int, int] = {}
    for k, v in lls.items():
        succs = by_start.get((v["role"], *v["end"]), [])
        if len(succs) == 1 and len(by_end.get((v["role"], *v["end"]), [])) == 1:
            succ_1to1[k] = succs[0]
            pred_1to1[succs[0]] = k

    chain_of: dict[int, int] = {}
    cid = 0
    for k in sorted(lls):
        if k in chain_of or k in pred_1to1:
            continue
        cur = k
        while cur is not None and cur not in chain_of:
            chain_of[cur] = cid
            cur = succ_1to1.get(cur)
        cid += 1
    for k in sorted(lls):
        if k not in chain_of:
            cur = k
            while cur is not None and cur not in chain_of:
                chain_of[cur] = cid
                cur = succ_1to1.get(cur)
            cid += 1

    return {
        "on_ramp": on_ramp,
        "off_ramp": off_ramp,
        "strict_on_ramp": strict_on_ramp,
        "strict_off_ramp": strict_off_ramp,
        "mainline": mainline,
        "h2a_traffic": on_ramp | adj_main_on,
        "h2b_traffic": off_ramp | adj_main_off,
        "chain_of": chain_of,
    }


def exid_family_tracks(family: str, root: Path, strict_ramp: bool = False):
    """Yield exiD tracks for `family` ('H2a' merge or 'H2b' exit)."""
    if family not in ("H2a", "H2b"):
        raise ValueError(f"Unsupported exiD family: {family}")
    cols = ["trackId", "frame", "xCenter", "yCenter", "xVelocity", "yVelocity",
            "laneletId", "laneChange", "leadDHW", "leadTHW"]
    for tracks_csv in exid_recordings(root):
        rec = tracks_csv.name[:2]
        rmeta = pd.read_csv(tracks_csv.with_name(f"{rec}_recordingMeta.csv")).iloc[0]
        loc_id = int(rmeta["locationId"])
        lmap = exid_location_map(str(root.resolve()), loc_id)
        on_set = lmap["strict_on_ramp"] if strict_ramp else lmap["on_ramp"]
        off_set = lmap["strict_off_ramp"] if strict_ramp else lmap["off_ramp"]
        main_set = lmap["mainline"]

        tmeta = pd.read_csv(tracks_csv.with_name(f"{rec}_tracksMeta.csv")).set_index("trackId")
        valid_classes = {
            int(tid): str(cls)
            for tid, cls in tmeta["class"].items()
            if str(cls).lower() not in VRU_CLASSES
        }
        df = pd.read_csv(tracks_csv, usecols=cols)
        df = df[df["trackId"].isin(valid_classes)]
        if df.empty:
            continue
        df["ll"] = _parse_lanelet_col(df["laneletId"])

        # Fast pre-filter on first/last mapped lanelet per track before slicing arrays
        df = df.sort_values(["trackId", "frame"], kind="mergesort")
        mapped = df[df["ll"] >= 0]
        if mapped.empty:
            continue
        first_ll = mapped.groupby("trackId", sort=False)["ll"].first()
        last_ll = mapped.groupby("trackId", sort=False)["ll"].last()
        if family == "H2a":
            keep_ids = set(first_ll.index[first_ll.isin(on_set) & last_ll.isin(main_set)])
        else:
            keep_ids = set(first_ll.index[first_ll.isin(main_set) & last_ll.isin(off_set)])
        if not keep_ids:
            continue

        sub = df[df["trackId"].isin(keep_ids)]
        for tid, g in sub.groupby("trackId", sort=True):
            tid_i = int(tid)
            first_l = int(first_ll.loc[tid_i])
            last_l = int(last_ll.loc[tid_i])
            strict = (first_l in lmap["strict_on_ramp"]) if family == "H2a" else (last_l in lmap["strict_off_ramp"])
            yield {
                "rec": f"exiD_{rec}",
                "location_id": loc_id,
                "track": tid_i,
                "cls": valid_classes[tid_i],
                "frames": g["frame"].to_numpy(),
                "pos": g[["xCenter", "yCenter"]].to_numpy(float),
                "vel": g[["xVelocity", "yVelocity"]].to_numpy(float),
                "lane": g["ll"].to_numpy(),
                "dhw": g["leadDHW"].to_numpy(float),
                "thw": g["leadTHW"].to_numpy(float),
                "lane_changes": int(g["laneChange"].sum()),
                "strict_ramp": bool(strict),
            }


def exid_traffic_samples(family: str, stride: int = 25) -> pd.DataFrame:
    """One row per motor-vehicle track per second on H2a/H2b ramp + adjacent mainline lanes."""
    if family not in ("H2a", "H2b"):
        raise ValueError(f"Unsupported exiD family: {family}")
    root = DATA / "exiD"
    cols = ["trackId", "frame", "xVelocity", "yVelocity", "leadDHW", "leadTHW", "laneletId"]
    zone_key = "h2a_traffic" if family == "H2a" else "h2b_traffic"
    out = []
    for tracks_csv in exid_recordings(root):
        rec = tracks_csv.name[:2]
        rmeta = pd.read_csv(tracks_csv.with_name(f"{rec}_recordingMeta.csv")).iloc[0]
        loc_id = int(rmeta["locationId"])
        lmap = exid_location_map(str(root.resolve()), loc_id)
        zone = lmap[zone_key]
        chain_of = lmap["chain_of"]

        tmeta = pd.read_csv(tracks_csv.with_name(f"{rec}_tracksMeta.csv")).set_index("trackId")
        valid_ids = set(
            int(tid) for tid, cls in tmeta["class"].items()
            if str(cls).lower() not in VRU_CLASSES
        )
        df = pd.read_csv(tracks_csv, usecols=cols)
        df = df[df["trackId"].isin(valid_ids)]
        if df.empty:
            continue
        df["ll"] = _parse_lanelet_col(df["laneletId"])

        # Compute lane flow speed across all highway lanelets (by second & longitudinal chain)
        hw = df[df["ll"].isin(chain_of)].copy()
        if hw.empty:
            continue
        hw["speed"] = np.hypot(hw["xVelocity"], hw["yVelocity"])
        hw["sec"] = hw["frame"] // stride
        hw["chain"] = hw["ll"].map(chain_of)
        hw["flow"] = hw.groupby(["sec", "chain"])["speed"].transform("median")

        first = hw.groupby("trackId")["frame"].transform("min")
        s = hw[((hw["frame"] - first) % stride == 0) & hw["ll"].isin(zone)]
        if s.empty:
            continue
        out.append(
            s[["speed", "leadDHW", "leadTHW", "flow"]]
            .rename(columns={"leadDHW": "dhw", "leadTHW": "thw"})
            .assign(rec=f"exiD_{rec}")
        )
    return pd.concat(out, ignore_index=True)
