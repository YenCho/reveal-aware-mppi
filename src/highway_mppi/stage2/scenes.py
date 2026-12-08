"""Town12 (train/dev) and Town13 (test) scene catalogs for H1, H2a, and H2b.

Implements ``design_doc/v1_submit/main.tex`` ("What data?"):
- 400 train and 80 dev scenes on Town12; 120 test scenes (40 per family) on Town13.
- Segments are selected from the Stage 1 OpenDRIVE survey
  (``experiments/stage1/results/map_survey_Town1{2,3}.json``).
- Adjacent-lane traffic speed and gap ranges come from ``highD`` / ``exiD``
  (``experiments/realdata/results/traffic_ranges.json``).
- The test runner refuses train and dev scenes (and any scene not on Town13).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from highway_mppi.config import DevelopmentConfig
from highway_mppi.stage2.contract import Stage2Obstacle
from highway_mppi.types import GoalRegion, Observation, Road, Route


PROJECT = Path(__file__).resolve().parents[3]
SURVEY_DIR = PROJECT / "experiments" / "stage1" / "results"
MAP_SEGMENTS_JSON = PROJECT / "configs" / "stage2_map_segments.json"
TRAFFIC_RANGES_JSON = PROJECT / "experiments" / "realdata" / "results" / "traffic_ranges.json"

FAMILIES = ("H1", "H2a", "H2b")
SPLIT_TOWNS = {"train": "Town12", "dev": "Town12", "test": "Town13"}
SPLIT_FAMILY_COUNTS = {
    "train": {"H1": 140, "H2a": 130, "H2b": 130},  # total 400 on Town12
    "dev": {"H1": 32, "H2a": 24, "H2b": 24},        # total 80 on Town12
    "test": {"H1": 40, "H2a": 40, "H2b": 40},       # total 120 on Town13
}
STAGE1_BRAKING_BOUNDARY_TTC_S = 1.72  # 43.0 m / 25 m/s measured in Stage 1


@dataclass(frozen=True)
class Stage2SceneSpec:
    scene_id: str
    split: str
    town: str
    family: str
    difficulty_band: str
    road_id: int
    lane_id: int
    spawn_s_m: float
    section_length_m: float
    driving_lanes: int
    ego_speed_mps: float
    hazard_kind: str
    reveal_ttc_s: float
    reveal_gap_m: float
    side_lanes: str
    adjacent_speed_mps: float
    adjacent_gap_m: float
    junction_id: int | None
    target_road_id: int | None
    abandon_mainline_road_id: int | None
    allowed_road_ids: tuple[int, ...]
    scene_sha256: str

    def to_dict(self) -> dict:
        d = asdict(self)
        d["allowed_road_ids"] = list(self.allowed_road_ids)
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "Stage2SceneSpec":
        copy = dict(data)
        copy["allowed_road_ids"] = tuple(int(x) for x in copy["allowed_road_ids"])
        return cls(**copy)


def _canonical_scene_hash(payload: dict) -> str:
    body = {k: v for k, v in payload.items() if k not in ("scene_id", "split", "scene_sha256")}
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_survey(town: str, survey_dir: Path = SURVEY_DIR) -> dict:
    path = survey_dir / f"map_survey_{town}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("map") != town:
        raise ValueError(f"Survey map mismatch in {path}: {data.get('map')!r} != {town!r}")
    return data


def load_traffic_ranges(path: Path = TRAFFIC_RANGES_JSON) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_map_segments(path: Path = MAP_SEGMENTS_JSON) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sample_band(rng: np.random.Generator, band: str) -> tuple[float, str]:
    """Stratified TTC_r and side-lane selection covering easy, boundary, and hard regimes."""
    if band == "easy":
        ttc = float(rng.uniform(2.15, 3.00))
        side = str(rng.choice(["both_free", "left_blocked", "right_blocked", "both_blocked"]))
    elif band == "boundary":
        # Around Stage 1 braking boundary (1.72 s): swerve vs brake regime transition
        ttc = float(rng.uniform(1.50, 2.15))
        side = str(rng.choice(["both_free", "left_blocked", "right_blocked"]))
    else:  # hard
        ttc = float(rng.uniform(1.20, 1.60))
        side = str(rng.choice(["both_free", "left_blocked", "right_blocked"]))
    return round(ttc, 3), side


def _generate_split_family(
    split: str,
    town: str,
    family: str,
    count: int,
    town_segments: dict,
    traffic_ranges: dict,
    rng: np.random.Generator,
    seen_hashes: set[str],
) -> list[Stage2SceneSpec]:
    tr = traffic_ranges[family]["proposed_range"]
    adj_v_lo, adj_v_hi = float(tr["speed_mps"][0]), float(tr["speed_mps"][1])
    adj_g_lo, adj_g_hi = float(tr["dhw_m"][0]), float(tr["dhw_m"][1])

    segs = town_segments[family]
    if not segs:
        raise ValueError(f"No OpenDRIVE segments available for {town}/{family}")

    # Pre-registered stratified mix: 25% easy, 50% boundary (discriminating!), 25% hard
    n_easy = count // 4
    n_hard = count // 4
    n_boundary = count - n_easy - n_hard
    bands = (["easy"] * n_easy) + (["boundary"] * n_boundary) + (["hard"] * n_hard)

    out: list[Stage2SceneSpec] = []
    idx = 0
    attempts = 0
    while len(out) < count:
        attempts += 1
        if attempts > count * 50:
            raise RuntimeError(f"Could not generate {count} unique scenes for {split}/{family}")
        band = bands[len(out)]
        seg = segs[(idx + attempts - 1) % len(segs)]
        adj_speed = round(float(rng.uniform(adj_v_lo, adj_v_hi)), 2)
        adj_gap = round(float(rng.uniform(adj_g_lo, adj_g_hi)), 2)
        spawn_s = round(float(rng.uniform(float(seg["s_min"]), float(seg["s_max"]))), 2)
        allowed = tuple(int(x) for x in seg["allowed_road_ids"])

        if family == "H1":
            ego_v = round(float(rng.uniform(20.0, 30.0)), 2)
            ttc_r, side_lanes = _sample_band(rng, band)
            gap_r = round(ego_v * ttc_r, 2)
            payload = {
                "town": town,
                "family": "H1",
                "difficulty_band": band,
                "road_id": int(seg["road_id"]),
                "lane_id": int(seg["middle_lane_id"]),
                "spawn_s_m": spawn_s,
                "section_length_m": round(float(seg["section_len"]), 1),
                "driving_lanes": 3,
                "ego_speed_mps": ego_v,
                "hazard_kind": "stopped_in_ego_lane",
                "reveal_ttc_s": ttc_r,
                "reveal_gap_m": gap_r,
                "side_lanes": side_lanes,
                "adjacent_speed_mps": adj_speed,
                "adjacent_gap_m": adj_gap,
                "junction_id": None,
                "target_road_id": int(seg["road_id"]),
                "abandon_mainline_road_id": None,
                "allowed_road_ids": list(allowed),
            }
        elif family == "H2a":
            ego_v = round(float(rng.uniform(10.0, 25.0)), 2)
            ttc_r = round(float(rng.uniform(2.2, 3.0) if band == "easy" else rng.uniform(1.6, 2.2) if band == "boundary" else rng.uniform(1.2, 1.6)), 3)
            gap_r = round(ego_v * ttc_r, 2)
            hazard_kind = str(rng.choice(["ramp_end_stopped", "mainline_braking_or_cutin"]))
            payload = {
                "town": town,
                "family": "H2a",
                "difficulty_band": band,
                "road_id": int(seg["road_id"]),
                "lane_id": int(seg["lane_id"]),
                "spawn_s_m": spawn_s,
                "section_length_m": round(float(seg["section_len"]), 1),
                "driving_lanes": int(seg["driving_lanes"]),
                "ego_speed_mps": ego_v,
                "hazard_kind": hazard_kind,
                "reveal_ttc_s": ttc_r,
                "reveal_gap_m": gap_r,
                "side_lanes": "mainline_left",
                "adjacent_speed_mps": adj_speed,
                "adjacent_gap_m": adj_gap,
                "junction_id": int(seg["junction_id"]),
                "target_road_id": int(seg["target_road_id"]),
                "abandon_mainline_road_id": None,
                "allowed_road_ids": list(allowed),
            }
        else:  # H2b
            ego_v = round(float(rng.uniform(10.0, 25.0)), 2)
            ttc_r = round(float(rng.uniform(2.2, 3.0) if band == "easy" else rng.uniform(1.6, 2.2) if band == "boundary" else rng.uniform(1.2, 1.6)), 3)
            gap_r = round(ego_v * ttc_r, 2)
            hazard_kind = str(rng.choice(["offramp_stopped", "offramp_cutin"]))
            payload = {
                "town": town,
                "family": "H2b",
                "difficulty_band": band,
                "road_id": int(seg["road_id"]),
                "lane_id": int(seg["lane_id"]),
                "spawn_s_m": spawn_s,
                "section_length_m": round(float(seg["section_len"]), 1),
                "driving_lanes": int(seg["driving_lanes"]),
                "ego_speed_mps": ego_v,
                "hazard_kind": hazard_kind,
                "reveal_ttc_s": ttc_r,
                "reveal_gap_m": gap_r,
                "side_lanes": "mainline_left_offramp_right",
                "adjacent_speed_mps": adj_speed,
                "adjacent_gap_m": adj_gap,
                "junction_id": int(seg["junction_id"]),
                "target_road_id": int(seg["target_road_id"]),
                "abandon_mainline_road_id": int(seg["abandon_mainline_road_id"]),
                "allowed_road_ids": list(allowed),
            }

        digest = _canonical_scene_hash(payload)
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        scene_id = f"{split}-{family.lower()}-{len(out) + 1:03d}"
        payload["allowed_road_ids"] = allowed
        out.append(Stage2SceneSpec(scene_id=scene_id, split=split, scene_sha256=digest, **payload))
        idx += 1
    return out


def build_stage2_catalogs(
    *,
    seed: int = 20261129,
    survey_dir: Path = SURVEY_DIR,
    map_segments_path: Path = MAP_SEGMENTS_JSON,
    traffic_ranges_path: Path = TRAFFIC_RANGES_JSON,
) -> dict[str, list[Stage2SceneSpec]]:
    """Deterministically build disjoint train (400, Town12), dev (80, Town12), and test (120, Town13) scenes."""
    # Validate survey metadata matches Town12/Town13
    load_survey("Town12", survey_dir)
    load_survey("Town13", survey_dir)
    segments = load_map_segments(map_segments_path)
    traffic_ranges = load_traffic_ranges(traffic_ranges_path)
    rng = np.random.default_rng(seed)
    seen_hashes: set[str] = set()
    catalogs: dict[str, list[Stage2SceneSpec]] = {}

    for split in ("train", "dev", "test"):
        town = SPLIT_TOWNS[split]
        split_scenes: list[Stage2SceneSpec] = []
        for family in FAMILIES:
            n = SPLIT_FAMILY_COUNTS[split][family]
            split_scenes.extend(
                _generate_split_family(
                    split, town, family, n, segments[town], traffic_ranges, rng, seen_hashes
                )
            )
        catalogs[split] = split_scenes
    return catalogs


def validate_test_scenes(
    test_scenes: list[Stage2SceneSpec],
    *,
    train_scenes: list[Stage2SceneSpec] = (),
    dev_scenes: list[Stage2SceneSpec] = (),
) -> None:
    """Hard test-runner guard: refuse any Town12, train, dev, or duplicate scene."""
    if not test_scenes:
        raise ValueError("Test scene list must not be empty")
    forbidden_ids = {s.scene_id for s in (*train_scenes, *dev_scenes)}
    forbidden_hashes = {s.scene_sha256 for s in (*train_scenes, *dev_scenes)}
    seen_test_hashes: set[str] = set()

    for scene in test_scenes:
        if scene.split != "test":
            raise ValueError(f"Test runner refuses non-test scene {scene.scene_id!r} (split={scene.split!r})")
        if scene.town != "Town13":
            raise ValueError(f"Test runner refuses non-Town13 scene {scene.scene_id!r} (town={scene.town!r})")
        if scene.family not in FAMILIES:
            raise ValueError(f"Unknown family {scene.family!r} in test scene {scene.scene_id!r}")
        if scene.scene_id in forbidden_ids or scene.scene_sha256 in forbidden_hashes:
            raise ValueError(f"Test runner refuses leaked train/dev scene {scene.scene_id!r}")
        expected_hash = _canonical_scene_hash(scene.to_dict())
        if scene.scene_sha256 != expected_hash:
            raise ValueError(f"Tampered scene_sha256 on {scene.scene_id!r}")
        if scene.scene_sha256 in seen_test_hashes:
            raise ValueError(f"Duplicate physical test scene {scene.scene_id!r}")
        seen_test_hashes.add(scene.scene_sha256)


def scene_to_local_observation(scene: Stage2SceneSpec, config: DevelopmentConfig) -> Observation:
    """Build the local CG-frame Observation at reveal (t_r) for offline checks and escape search."""
    lw = 3.5
    ego_len = config.vehicle.length_m
    ego_wid = config.vehicle.width_m
    obs_len = ego_len
    obs_wid = ego_wid
    v0 = scene.ego_speed_mps
    state = np.array([0.0, 0.0, 0.0, v0, 0.0, 0.0, 0.0], dtype=float)
    obstacles: list[Stage2Obstacle] = []

    if scene.family == "H1":
        # Ego in middle lane (y=0); left lane centre +3.5, right lane centre -3.5
        road = Road(y_min=-1.5 * lw, y_max=1.5 * lw, lane_width=lw)
        obs_x = scene.reveal_gap_m + 0.5 * ego_len + 0.5 * obs_len
        obstacles.append(Stage2Obstacle(x=obs_x, y=0.0, length=obs_len, width=obs_wid, vx=0.0, vy=0.0, actor_id="hazard"))
        if scene.side_lanes in ("left_blocked", "both_blocked"):
            obstacles.append(Stage2Obstacle(
                x=max(8.0, obs_x * 0.45), y=lw, length=obs_len, width=obs_wid,
                vx=scene.adjacent_speed_mps * 0.6, vy=0.0, actor_id="blocker_left",
            ))
            obstacles.append(Stage2Obstacle(
                x=2.0, y=lw, length=obs_len, width=obs_wid,
                vx=v0, vy=0.0, actor_id="alongside_left",
            ))
        if scene.side_lanes in ("right_blocked", "both_blocked"):
            obstacles.append(Stage2Obstacle(
                x=max(8.0, obs_x * 0.45), y=-lw, length=obs_len, width=obs_wid,
                vx=scene.adjacent_speed_mps * 0.6, vy=0.0, actor_id="blocker_right",
            ))
            obstacles.append(Stage2Obstacle(
                x=2.0, y=-lw, length=obs_len, width=obs_wid,
                vx=v0, vy=0.0, actor_id="alongside_right",
            ))
        goal_x = max(140.0, obs_x + 45.0)
        return Observation(
            state=state, road=road, obstacles=tuple(obstacles), sim_time_s=0.0,
            target_speed_m_s=v0, goal_x_m=goal_x,
        )

    if scene.family == "H2a":
        # Ego in on-ramp acceleration lane (y=0), merging left into target mainline lane (y=+3.5)
        obs_x = scene.reveal_gap_m + 0.5 * ego_len + 0.5 * obs_len
        goal_x = max(120.0, obs_x + 40.0)
        road = Road(
            y_min=-0.5 * lw,
            y_max=2.5 * lw,
            lane_width=lw,
            boundaries=(
                (-20.0, -0.5 * lw, 2.5 * lw),
                (obs_x + 15.0, -0.5 * lw, 2.5 * lw),
                (obs_x + 55.0, 0.5 * lw, 2.5 * lw),
                (goal_x + 120.0, 0.5 * lw, 2.5 * lw),
            ),
        )
        route = Route(points=((-10.0, 0.0), (obs_x * 0.5, 0.5 * lw), (obs_x + 20.0, lw), (goal_x + 100.0, lw)))
        goal_region = GoalRegion(x_min=obs_x + 15.0, x_max=goal_x + 80.0, y_min=0.5 * lw, y_max=2.5 * lw)
        if scene.hazard_kind == "ramp_end_stopped":
            obstacles.append(Stage2Obstacle(x=obs_x, y=0.0, length=obs_len, width=obs_wid, vx=0.0, vy=0.0, actor_id="hazard"))
        else:
            obstacles.append(Stage2Obstacle(
                x=obs_x, y=lw, length=obs_len, width=obs_wid,
                vx=max(2.0, scene.adjacent_speed_mps * 0.35), vy=0.0, actor_id="hazard",
            ))
        return Observation(
            state=state, road=road, obstacles=tuple(obstacles), sim_time_s=0.0,
            target_speed_m_s=v0, goal_x_m=goal_x, route=route, goal_region=goal_region,
        )

    # H2b: Ego in rightmost mainline lane (y=0), exiting right into off-ramp deceleration lane (y=-3.5)
    obs_x = scene.reveal_gap_m + 0.5 * ego_len + 0.5 * obs_len
    goal_x = max(120.0, obs_x + 40.0)
    road = Road(y_min=-1.5 * lw, y_max=2.5 * lw, lane_width=lw)
    route = Route(points=((-10.0, 0.0), (obs_x * 0.5, -0.5 * lw), (obs_x + 20.0, -lw), (goal_x + 100.0, -lw)))
    goal_region = GoalRegion(x_min=obs_x + 15.0, x_max=goal_x + 80.0, y_min=-1.5 * lw, y_max=-0.5 * lw)
    vx_h = 0.0 if scene.hazard_kind == "offramp_stopped" else max(2.0, scene.adjacent_speed_mps * 0.35)
    obstacles.append(Stage2Obstacle(x=obs_x, y=-lw, length=obs_len, width=obs_wid, vx=vx_h, vy=0.0, actor_id="hazard"))
    return Observation(
        state=state, road=road, obstacles=tuple(obstacles), sim_time_s=0.0,
        target_speed_m_s=v0, goal_x_m=goal_x, route=route, goal_region=goal_region,
    )


def key_case_observations(config: DevelopmentConfig) -> dict[str, Observation]:
    """Return the two calibrated Stage 1 / v1_submit H1 key cases at 25 m/s."""
    lw = 3.5
    ego_len = config.vehicle.length_m
    ego_wid = config.vehicle.width_m
    state = np.array([0.0, 0.0, 0.0, 25.0, 0.0, 0.0, 0.0], dtype=float)
    road = Road(y_min=-1.5 * lw, y_max=1.5 * lw, lane_width=lw)

    # Key case 1: H1, 25 m/s, d_r = 75 m, both sides blocked -> stop needs 43.0 m (< 75 m), stops without contact
    x1 = 75.0 + ego_len
    obs_case1 = (
        Stage2Obstacle(x=x1, y=0.0, length=ego_len, width=ego_wid, vx=0.0, vy=0.0, actor_id="hazard"),
        Stage2Obstacle(x=4.0, y=lw, length=ego_len, width=ego_wid, vx=20.0, vy=0.0, actor_id="left_block_1"),
        Stage2Obstacle(x=28.0, y=lw, length=ego_len, width=ego_wid, vx=15.0, vy=0.0, actor_id="left_block_2"),
        Stage2Obstacle(x=4.0, y=-lw, length=ego_len, width=ego_wid, vx=20.0, vy=0.0, actor_id="right_block_1"),
        Stage2Obstacle(x=28.0, y=-lw, length=ego_len, width=ego_wid, vx=15.0, vy=0.0, actor_id="right_block_2"),
    )

    # Key case 2: H1, 25 m/s, d_r = 37.5 m, left free, right blocked -> braking needs 43.0 m > 37.5 m, must swerve left
    x2 = 37.5 + ego_len
    obs_case2 = (
        Stage2Obstacle(x=x2, y=0.0, length=ego_len, width=ego_wid, vx=0.0, vy=0.0, actor_id="hazard"),
        Stage2Obstacle(x=4.0, y=-lw, length=ego_len, width=ego_wid, vx=22.0, vy=0.0, actor_id="right_block_1"),
        Stage2Obstacle(x=24.0, y=-lw, length=ego_len, width=ego_wid, vx=20.0, vy=0.0, actor_id="right_block_2"),
    )

    return {
        "H1_25mps_dr75_both_blocked": Observation(
            state=state.copy(), road=road, obstacles=obs_case1,
            sim_time_s=0.0, target_speed_m_s=25.0, goal_x_m=160.0,
        ),
        "H1_25mps_dr37.5_left_free": Observation(
            state=state.copy(), road=road, obstacles=obs_case2,
            sim_time_s=0.0, target_speed_m_s=25.0, goal_x_m=140.0,
        ),
    }
