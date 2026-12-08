"""Minimal OpenDRIVE reader for the Stage 1 map survey (no CARLA needed).

Only what Town12/Town13 use is supported: <line> and <arc> plan-view
geometry, cubic lane widths and lane offsets. Anything else raises, so a
silent mis-read cannot happen.

Coordinates are OpenDRIVE (x east, y north). CARLA's world frame is
(x, -y): use `to_carla()` before comparing with simulator positions.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Poly3:
    s: float  # start (road s for laneOffset, section-relative sOffset for widths)
    a: float
    b: float
    c: float
    d: float

    def __call__(self, ds: float) -> float:
        return self.a + ds * (self.b + ds * (self.c + ds * self.d))


def eval_piecewise(polys: list[Poly3], s: float) -> float:
    if not polys:
        return 0.0
    p = polys[0]
    for q in polys:
        if q.s <= s + 1e-9:
            p = q
        else:
            break
    return p(s - p.s)


@dataclass
class Geometry:
    s: float
    x: float
    y: float
    hdg: float
    length: float
    curvature: float  # 0 for a line

    def pose(self, s: float) -> tuple[float, float, float]:
        ds = min(max(s - self.s, 0.0), self.length)
        k = self.curvature
        if abs(k) < 1e-12:
            return (self.x + ds * math.cos(self.hdg), self.y + ds * math.sin(self.hdg), self.hdg)
        h = self.hdg + k * ds
        return (self.x + (math.sin(h) - math.sin(self.hdg)) / k,
                self.y - (math.cos(h) - math.cos(self.hdg)) / k, h)


@dataclass
class Lane:
    id: int
    type: str
    widths: list[Poly3]
    pred: int | None
    succ: int | None

    def width(self, ds: float) -> float:
        return eval_piecewise(self.widths, ds)


@dataclass
class LaneSection:
    s: float
    lanes: dict[int, Lane]  # by id; 0 (centre) omitted
    end: float = math.nan   # filled after parsing


@dataclass
class Road:
    id: int
    name: str
    length: float
    junction: int
    speed_kmh: float | None
    pred: tuple[str, int, str | None] | None  # (elementType, id, contactPoint)
    succ: tuple[str, int, str | None] | None
    geoms: list[Geometry]
    lane_offset: list[Poly3]
    sections: list[LaneSection]

    def pose(self, s: float) -> tuple[float, float, float]:
        g = self.geoms[0]
        for q in self.geoms:
            if q.s <= s + 1e-9:
                g = q
        return g.pose(s)

    def section_at(self, s: float) -> LaneSection:
        sec = self.sections[0]
        for q in self.sections:
            if q.s <= s + 1e-9:
                sec = q
        return sec

    def lane_t(self, lane_id: int, s: float) -> float:
        """Lateral offset of the lane centre at s (left positive)."""
        sec = self.section_at(s)
        ds = s - sec.s
        t = eval_piecewise(self.lane_offset, s)
        step = 1 if lane_id > 0 else -1
        for i in range(step, lane_id, step):
            t += step * sec.lanes[i].width(ds)
        return t + step * sec.lanes[lane_id].width(ds) / 2

    def lane_xy(self, lane_id: int, s: float) -> tuple[float, float]:
        x, y, h = self.pose(s)
        t = self.lane_t(lane_id, s)
        return x - t * math.sin(h), y + t * math.cos(h)

    def max_abs_curvature(self, s0: float = 0.0, s1: float = math.inf) -> float:
        k = 0.0
        for g in self.geoms:
            if g.s < s1 and g.s + g.length > s0:
                k = max(k, abs(g.curvature))
        return k


@dataclass
class Connection:
    incoming: int
    connecting: int
    contact: str
    lane_links: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class Junction:
    id: int
    connections: list[Connection]


def _poly(el, s_attr: str) -> Poly3:
    return Poly3(float(el.get(s_attr)), float(el.get("a")), float(el.get("b")),
                 float(el.get("c")), float(el.get("d")))


def _link(el):
    if el is None:
        return None
    cp = el.get("contactPoint")
    return (el.get("elementType"), int(el.get("elementId")), cp)


def _parse_road(el) -> Road:
    speed = None
    t = el.find("type")
    if t is not None and t.find("speed") is not None:
        sp = t.find("speed")
        v = float(sp.get("max"))
        unit = sp.get("unit", "m/s")
        speed = v if unit == "km/h" else v * 3.6 if unit == "m/s" else v * 1.609344
    geoms = []
    for g in el.find("planView").findall("geometry"):
        kind = list(g)[0]
        if kind.tag == "line":
            k = 0.0
        elif kind.tag == "arc":
            k = float(kind.get("curvature"))
        else:
            raise ValueError(f"road {el.get('id')}: unsupported geometry <{kind.tag}>")
        geoms.append(Geometry(float(g.get("s")), float(g.get("x")), float(g.get("y")),
                              float(g.get("hdg")), float(g.get("length")), k))
    lanes_el = el.find("lanes")
    offs = [_poly(o, "s") for o in lanes_el.findall("laneOffset")]
    sections = []
    for sec in lanes_el.findall("laneSection"):
        lanes = {}
        for side in ("left", "right"):
            se = sec.find(side)
            if se is None:
                continue
            for ln in se.findall("lane"):
                lk = ln.find("link")
                pred = succ = None
                if lk is not None:
                    if lk.find("predecessor") is not None:
                        pred = int(lk.find("predecessor").get("id"))
                    if lk.find("successor") is not None:
                        succ = int(lk.find("successor").get("id"))
                lid = int(ln.get("id"))
                lanes[lid] = Lane(lid, ln.get("type"), [_poly(w, "sOffset") for w in ln.findall("width")],
                                  pred, succ)
        sections.append(LaneSection(float(sec.get("s")), lanes))
    length = float(el.get("length"))
    for a, b in zip(sections, sections[1:] + [None]):
        a.end = b.s if b is not None else length
    link = el.find("link")
    return Road(int(el.get("id")), el.get("name", ""), length, int(el.get("junction")), speed,
                _link(link.find("predecessor")) if link is not None else None,
                _link(link.find("successor")) if link is not None else None,
                geoms, offs, sections)


def _parse_junction(el) -> Junction:
    conns = []
    for c in el.findall("connection"):
        conn = Connection(int(c.get("incomingRoad")), int(c.get("connectingRoad")), c.get("contactPoint"))
        conn.lane_links = [(int(l.get("from")), int(l.get("to"))) for l in c.findall("laneLink")]
        conns.append(conn)
    return Junction(int(el.get("id")), conns)


def load(path: Path) -> tuple[dict[int, Road], dict[int, Junction]]:
    roads: dict[int, Road] = {}
    juncs: dict[int, Junction] = {}
    depth = 0
    for ev, el in ET.iterparse(path, events=("start", "end")):
        if ev == "start":
            depth += 1
            continue
        depth -= 1
        if depth != 1:          # only direct children of <OpenDRIVE>
            continue
        if el.tag == "road":
            r = _parse_road(el)
            roads[r.id] = r
        elif el.tag == "junction":
            j = _parse_junction(el)
            juncs[j.id] = j
        el.clear()
    return roads, juncs


def to_carla(x: float, y: float) -> tuple[float, float]:
    return x, -y
