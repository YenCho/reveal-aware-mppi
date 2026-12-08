"""Shared disk format, raw ZIP access and grouped dataset splits.

Dataset observations contain only present-time planner inputs. Source metadata
and split IDs stay outside Observation and never enter the learned encoder.
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import yaml

from highway_mppi.config import load_config
from highway_mppi.learned import config_fingerprint
from highway_mppi.types import GoalRegion, Observation, Obstacle, Road, Route

SCHEMA_VERSION = 1
SPLITS = ("train", "dev", "test")


class RawSource:
    """Read individual members of an archive or a directory without extraction."""

    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        self.archive = None
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        if not self.path.is_dir() and not zipfile.is_zipfile(self.path):
            raise ValueError("raw dataset must be a ZIP archive or extracted directory")

    def __enter__(self):
        if not self.path.is_dir():
            self.archive = zipfile.ZipFile(self.path)
        return self

    def __exit__(self, *_):
        if self.archive is not None:
            self.archive.close()
            self.archive = None

    def names(self):
        if self.path.is_dir():
            return sorted(str(path.relative_to(self.path).as_posix())
                          for path in self.path.rglob("*") if path.is_file())
        if self.archive is None:
            raise RuntimeError("RawSource must be used as a context manager")
        return sorted(name for name in self.archive.namelist() if not name.endswith("/"))

    def _local_path(self, name):
        result = (self.path / name).resolve()
        if not result.is_relative_to(self.path):
            raise ValueError("raw member escapes source directory")
        return result

    @contextmanager
    def open_text(self, name):
        if self.path.is_dir():
            with self._local_path(name).open(encoding="utf-8-sig", newline="") as stream:
                yield stream
        else:
            if self.archive is None:
                raise RuntimeError("RawSource must be used as a context manager")
            with self.archive.open(name) as raw:
                with io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream:
                    yield stream

    def read_bytes(self, name):
        if self.path.is_dir():
            return self._local_path(name).read_bytes()
        if self.archive is None:
            raise RuntimeError("RawSource must be used as a context manager")
        return self.archive.read(name)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def save_config(path, config):
    Path(path).write_text(yaml.safe_dump({"schema_version": 1, "stage": "development", **asdict(config)},
                                       sort_keys=False), encoding="utf-8")


def serialize_observation(observation):
    value = asdict(observation)
    value["state"] = np.asarray(observation.state, dtype=float).tolist()
    # Validate all scalar values and reject an accidental future object early.
    json.dumps(value, allow_nan=False)
    return value


def deserialize_observation(value):
    required = {"state", "road", "obstacles", "sim_time_s", "target_speed_m_s", "goal_x_m"}
    optional = {"route", "goal_region"}
    if not isinstance(value, dict) or not required <= set(value) or set(value) - required - optional:
        raise ValueError("observation fields differ from the shared planner contract")
    state = np.asarray(value["state"], dtype=float)
    if state.shape != (7,) or not np.isfinite(state).all() or state[3] < 0:
        raise ValueError("observation needs a finite forward-only state[7]")
    road = dict(value["road"])
    road["boundaries"] = tuple(tuple(point) for point in road.get("boundaries", ()))
    route = value.get("route")
    result = Observation(state=state, road=Road(**road),
        obstacles=tuple(Obstacle(**item) for item in value["obstacles"]),
        sim_time_s=float(value["sim_time_s"]), target_speed_m_s=float(value["target_speed_m_s"]),
        goal_x_m=float(value["goal_x_m"]),
        route=None if route is None else Route(tuple(tuple(point) for point in route["points"])),
        goal_region=None if value.get("goal_region") is None else GoalRegion(**value["goal_region"]))
    if not np.isfinite([result.sim_time_s, result.target_speed_m_s, result.goal_x_m]).all():
        raise ValueError("observation scalar inputs must be finite")
    if result.target_speed_m_s < 0:
        raise ValueError("target speed must be nonnegative")
    return result


def assign_split(group_id, seed=101, train_fraction=.7, dev_fraction=.15):
    """Stable per-group assignment, including when importing a subset later."""
    if not 0 < train_fraction < 1 or not 0 < dev_fraction < 1 or train_fraction + dev_fraction >= 1:
        raise ValueError("train/dev fractions must be positive with a positive test remainder")
    digest = hashlib.sha256(f"{seed}:{group_id}".encode()).digest()
    fraction = int.from_bytes(digest[:8], "big") / 2**64
    return "train" if fraction < train_fraction else ("dev" if fraction < train_fraction + dev_fraction else "test")


def partition_records(records, *, seed=101, train_fraction=.7, dev_fraction=.15, split_map=None):
    """Preserve explicit whole-group splits or assign stable hashes.

    Tiny imports can have an empty split; this is reported, never repaired by
    moving individual samples. Callers can supply an explicit recording map.
    """
    records = [dict(row) for row in records]
    mapping = {} if split_map is None else dict(split_map)
    for row in records:
        group = row["group_id"]
        split = mapping.get(group, row.get("split"))
        if split is None:
            split = assign_split(group, seed, train_fraction, dev_fraction)
        if split not in SPLITS:
            raise ValueError(f"invalid split {split!r} for {group}")
        row["split"] = split
    validate_records(records)
    return records


def validate_records(records):
    ids, groups, roots, recordings, locations, location_holdouts = {}, {}, {}, {}, {}, set()
    for row in records:
        if not {"sample_id", "source", "group_id", "scene_id", "observation"} <= set(row):
            raise ValueError("dataset record lacks identity, source, group or observation")
        for key in ("sample_id", "source", "group_id", "scene_id"):
            if not isinstance(row[key], str) or not row[key]:
                raise ValueError(f"record {key} must be a nonempty string")
        if row["sample_id"] in ids:
            raise ValueError(f"duplicate sample_id: {row['sample_id']}")
        ids[row["sample_id"]] = row
        deserialize_observation(row["observation"])
        real_key = location_key = None
        if row["source"] in ("highd", "exid"):
            recording, location = str(row.get("recording_id", "")), str(row.get("location_id", ""))
            if not recording.isdigit() or not location.isdigit():
                raise ValueError("real dataset records need numeric recording_id and location_id provenance")
            real_key = (row["source"], str(int(recording)))
            location_key = (row["source"], str(int(location)))
            if row["group_id"] == f"{row['source']}:location:{location_key[1]}":
                location_holdouts.add(location_key)
        if "split" in row:
            if row["split"] not in SPLITS:
                raise ValueError("split must be train/dev/test")
            group = row["group_id"]
            previous = groups.setdefault(group, row["split"])
            if previous != row["split"]:
                raise ValueError(f"group leaks across splits: {group}")
            if "root_id" in row:
                root = row["root_id"]
                if not isinstance(root, str) or not root:
                    raise ValueError("record root_id must be a nonempty string")
                if roots.setdefault(root, row["split"]) != row["split"]:
                    raise ValueError(f"root leaks across splits: {root}")
            if real_key is not None:
                previous = recordings.setdefault(real_key, row["split"])
                if previous != row["split"]:
                    raise ValueError(f"recording leaks across splits despite renamed group: {real_key}")
                locations.setdefault(location_key, set()).add(row["split"])
    for key in location_holdouts:
        if len(locations.get(key, ())) > 1:
            raise ValueError(f"location holdout leaks across splits: {key}")
    for row in ids.values():
        if "parent_sample_id" not in row:
            continue
        parent_id = row["parent_sample_id"]
        if not isinstance(parent_id, str) or parent_id not in ids:
            raise ValueError("augmented sample needs its original parent in the dataset")
        parent = ids[parent_id]
        if (row.get("split") != "train" or parent.get("split") != "train"
                or "parent_sample_id" in parent or row["source"] not in {"highd", "exid"}
                or any(row.get(key) != parent.get(key) for key in
                       ("source", "recording_id", "location_id", "group_id", "scene_id"))
                or row.get("root_id") != parent.get("root_id", parent["scene_id"])
                or not isinstance(row.get("metadata", {}).get("perturbation"), dict)):
            raise ValueError(f"augmented sample crosses parent lineage or train split: {row['sample_id']}")


def dataset_digest(records):
    digest = hashlib.sha256()
    for row in records:
        digest.update(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def write_dataset(output, records, config, *, manifest=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name in ("observations.jsonl", "planner_config.yaml", "manifest.json"):
        if (output / name).exists():
            raise FileExistsError(f"refusing to replace dataset file: {output / name}")
    records = list(records)
    if not records:
        raise ValueError("no supported observations were produced; inspect import filters")
    validate_records(records)
    temporary = output / "observations.jsonl.tmp"
    with temporary.open("x", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    save_config(output / "planner_config.yaml", config)
    payload = {} if manifest is None else dict(manifest)
    payload.update(schema_version=SCHEMA_VERSION, observations=len(records),
        sources=dict(Counter(row["source"] for row in records)),
        groups=len({row["group_id"] for row in records}),
        split_counts=dict(Counter(row.get("split", "unassigned") for row in records)),
        config_sha256=config_fingerprint(config), observations_sha256=dataset_digest(records),
        feature_contract="current Observation only; metadata and IDs excluded")
    temporary.replace(output / "observations.jsonl")
    write_json(output / "manifest.json", payload)
    return payload


def read_dataset(directory, *, allow_legacy=True):
    directory = Path(directory)
    raw = (directory / "observations.jsonl").read_text(encoding="utf-8")
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    legacy_id = hashlib.sha256(raw.encode()).hexdigest()[:16]
    for index, row in enumerate(records):
        if "sample_id" not in row:
            if not allow_legacy:
                raise ValueError("legacy dataset has no stable sample identities")
            if {"group", "scene_id", "snapshot"} <= row.keys():
                # The original six-family CARLA pilot used a fixed seed per
                # group. Subsets must retain identities across file digests.
                row.update(source="synthetic", group_id=f"synthetic:legacy-pilot:{row['group']}",
                           sample_id=f"synthetic:legacy-pilot:{row['scene_id']}:{row['snapshot']}")
                continue
            row.update(sample_id=f"synthetic:legacy:{legacy_id}:{index}", source="synthetic",
                identity_provenance="file_local_only",
                group_id=f"synthetic:legacy:{legacy_id}:{row.get('group', row.get('scene_id', index))}")
    validate_records(records)
    config = load_config(directory / "planner_config.yaml")
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if "schema_version" in manifest and (type(manifest["schema_version"]) is not int
                                           or manifest["schema_version"] != SCHEMA_VERSION):
        raise ValueError("unsupported dataset schema_version")
    if manifest.get("schema_version") == SCHEMA_VERSION:
        if manifest.get("observations_sha256") != dataset_digest(records):
            raise ValueError("dataset observations differ from the manifest")
        if manifest.get("config_sha256") != config_fingerprint(config):
            raise ValueError("dataset model/cost/validation contract differs from its manifest")
    return records, [deserialize_observation(row["observation"]) for row in records], config
