"""exiD current-observation import contracts using small georeferenced maps."""

import csv
import io
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zipfile
import zlib

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from highway_mppi.config import load_config
from highway_mppi.data.exid import _LaneletMap, _slice, _utm32, augment_exid, iter_exid
from highway_mppi.data.common import deserialize_observation
from highway_mppi.data.perturbation import PerturbationSettings


def csv_text(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def gps(x, y, north=False):
    """Small fixture map around UTM's central meridian, with independent axes."""
    east, northing = (-y, x) if north else (x, y)
    return 50 + northing / 111229.0, 9 + east / (111229.0 * math.cos(math.radians(50)))


def map_text(*, north=False, duplicate=False, bent=False, ramp=False):
    nodes, ways = [], []
    node_id = 1
    # The remote lane is disconnected and must never enlarge the corridor.
    for way_id, y in ((11, 1.75), (12, -1.75), (13, 5.25), (14, 21.75), (15, 18.25)):
        ids = []
        for x in ((-150, 0, -20, 150) if bent else (-150, 150)):
            lat, lon = gps(x, y, north)
            ids.append(node_id)
            nodes.append(f'<node id="{node_id}" lat="{lat:.12f}" lon="{lon:.12f}"/>')
            node_id += 1
        ways.append(f'<way id="{way_id}">' + ''.join(f'<nd ref="{i}"/>' for i in ids) + '</way>')
    relations = []
    for identifier, left, right in ((100, 11, 12), (101, 13, 11), (103, 14, 15)):
        ramp_tag = '<tag k="onramp" v="yes"/>' if ramp and identifier == 100 else ''
        relations.append(f'<relation id="{identifier}"><member type="way" role="left" ref="{left}"/>'
                         f'<member type="way" role="right" ref="{right}"/>'
                         f'<tag k="type" v="lanelet"/><tag k="subtype" v="highway"/>{ramp_tag}</relation>')
    if duplicate:
        relations.append('<relation id="102"><member type="way" role="left" ref="11"/>'
                         '<member type="way" role="right" ref="12"/>'
                         '<tag k="type" v="lanelet"/><tag k="subtype" v="highway"/></relation>')
    return ('<osm>' + ''.join(nodes + ways + relations) + '</osm>').encode()


def _background(width, height):
    def chunk(kind, value):
        return struct.pack(">I", len(value)) + kind + value + struct.pack(">I", zlib.crc32(kind + value))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes((width + 1) * height))) + chunk(b"IEND", b""))


def fixture_files(*, north=False, outside=False, duplicate=False, bent=False,
                  future_shift=False, no_map=False, photograph=False, ramp=False):
    origin = _utm32(50, 9)
    origin -= [150., -50.] if photograph else [0., 0.]
    meta = {"recordingId": 0, "locationId": 0, "frameRate": 25, "speedLimit": 27.7778,
            "xUtmOrigin": origin[0], "yUtmOrigin": origin[1]}
    if photograph:
        meta["orthoPxToMeter"] = 1.
    tracks_meta = [
        {"recordingId": 0, "trackId": 0, "initialFrame": 0, "finalFrame": 100,
         "numFrames": 101, "width": 1.8, "length": 4.5, "class": "car"},
        {"recordingId": 0, "trackId": 1, "initialFrame": 0, "finalFrame": 100,
         "numFrames": 101, "width": 2.0, "length": 6.0, "class": "truck"},
    ]
    rows = []
    for track in (0, 1):
        for frame in range(101) if photograph else (0, 25, 50, 75, 100):
            x, y = ((0., 0.) if track == 0 else (20., 3.5))
            if north:
                x, y = -y, x
            if outside and track == 0:
                x, y = 50., 50.
            if future_shift and frame > 50:
                x, y = 100000., -100000.
            if ramp and track == 0:
                if frame >= 50:
                    y = 3.5
            if photograph:
                x += 150. + (frame - 50) * (12 if track == 0 else 10) / 25
                y -= 50.
            rows.append({"recordingId": 0, "trackId": track, "frame": frame,
                         "xCenter": x, "yCenter": y, "heading": 90 if north else 0,
                         "width": 1.8 if track == 0 else 2., "length": 4.5 if track == 0 else 6.,
                         "xVelocity": 0 if north else (12 if track == 0 else 10),
                         "yVelocity": (12 if track == 0 else 10) if north else 0,
                         "laneletId": ("100;102" if duplicate and track == 0 else
                                       "101" if ramp and track == 0 and frame >= 50 else "100"),
                         "laneChange": 0})
    result = {"data/00_recordingMeta.csv": csv_text([meta]).encode(),
              "data/00_tracksMeta.csv": csv_text(tracks_meta).encode(),
              "data/00_tracks.csv": csv_text(rows).encode()}
    if not no_map:
        result["maps/lanelet2/place/location0.osm"] = map_text(north=north, duplicate=duplicate, bent=bent, ramp=ramp)
    if photograph:
        result["data/00_background.png"] = _background(400, 100)
    return result


class ExidImportTests(unittest.TestCase):
    def source(self, directory, *, zipped=True, **kwargs):
        files = fixture_files(**kwargs)
        path = Path(directory) / ("exid.zip" if zipped else "extracted")
        if zipped:
            with zipfile.ZipFile(path, "w") as archive:
                for name, value in files.items():
                    archive.writestr(name, value)
        else:
            for name, value in files.items():
                destination = path / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(value)
        return path

    def test_projection_central_meridian_known_coordinates(self):
        np.testing.assert_allclose(_utm32(0, 9), [500000, 0], atol=1e-8)
        np.testing.assert_allclose(_utm32(50, 9), [500000, 5538630.703], atol=.01)

    def test_zip_and_directory_have_identical_current_observations(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = self.source(directory)
            extracted = self.source(directory, zipped=False)
            first = list(iter_exid(archive, ["00"], max_samples_per_recording=1))
            second = list(iter_exid(extracted, [0], max_samples_per_recording=1))
            self.assertEqual(first, second)
            self.assertEqual(first[0]["sample_id"], "exid:00:50:0")
            self.assertEqual(first[0]["group_id"], "exid:recording:00")
            self.assertFalse(first[0]["metadata"]["future_measurements_used"])

    def test_shared_boundary_corridor_does_not_fill_disconnected_road(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = list(iter_exid(self.source(directory), max_samples_per_recording=1))
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["metadata"]["corridor_lanelet_ids"], ["100", "101"])
            obs = deserialize_observation(row["observation"])
            self.assertGreater(obs.road.y_min, -2.)
            self.assertLess(obs.road.y_max, 6.)
            self.assertAlmostEqual(obs.road.lane_width, 3.5, delta=.03)
            self.assertLessEqual(len(obs.road.boundaries), 49)
            self.assertEqual(obs.obstacles[-1].actor_id, "exid:map_end")

    def test_heading_degrees_and_world_velocities_are_transformed_to_body(self):
        with tempfile.TemporaryDirectory() as directory:
            row = next(iter_exid(self.source(directory, north=True), max_samples_per_recording=1))
            obs = deserialize_observation(row["observation"])
            self.assertAlmostEqual(obs.state[2], 0., delta=.002)
            self.assertAlmostEqual(obs.state[3], 12., places=6)
            self.assertAlmostEqual(obs.state[4], 0., places=6)
            self.assertAlmostEqual(obs.obstacles[0].x, 20., delta=.02)
            self.assertAlmostEqual(obs.obstacles[0].y, 3.5, delta=.02)
            self.assertAlmostEqual(obs.obstacles[0].vx, 10., delta=.02)
            self.assertEqual(obs.state[5], 0.)
            self.assertIn("unavailable", row["metadata"]["state_approximations"]["steering_angle_rad"])

    def test_future_measurements_cannot_change_current_inputs(self):
        with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as two:
            original = list(iter_exid(self.source(one), max_samples_per_recording=1))
            changed = list(iter_exid(self.source(two, future_shift=True), max_samples_per_recording=1))
            self.assertEqual(original, changed)

    def test_map_outside_and_ambiguous_annotated_lanelets_are_skipped(self):
        for kwargs, reason in (({"outside": True}, "ego_outside_annotated_lanelet"),
                               ({"duplicate": True}, "ambiguous_current_lanelet"),
                               ({"bent": True}, "unsupported_curved_or_nonmonotone_route")):
            with self.subTest(kwargs=kwargs), tempfile.TemporaryDirectory() as directory:
                stats = {}
                rows = list(iter_exid(self.source(directory, **kwargs), max_samples_per_recording=1, stats=stats))
                self.assertEqual(rows, [])
                self.assertEqual(stats["skip_reasons"][reason], 1)

    def test_missing_map_is_counted_without_a_fabricated_width_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            stats = {}
            self.assertEqual(list(iter_exid(self.source(directory, no_map=True), stats=stats)), [])
            self.assertEqual(stats["skip_reasons"], {"missing_or_ambiguous_lanelet_map": 1})

    def test_metadata_selection_retains_only_current_selected_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            stats = {}
            rows = list(iter_exid(self.source(directory), max_samples_per_recording=1,
                                  max_neighbors=0, split_by="location", stats=stats))
            self.assertEqual(stats["trajectory_rows_scanned"], 10)
            self.assertEqual(stats["trajectory_rows_retained"], 2)
            self.assertEqual(stats["selected_frames"], 1)
            self.assertEqual(rows[0]["group_id"], "exid:location:0")
            # The map end remains represented even when physical neighbours
            # are disabled by the caller.
            self.assertEqual(len(rows[0]["observation"]["obstacles"]), 1)

    def test_requested_missing_recording_and_invalid_options_fail_clearly(self):
        with tempfile.TemporaryDirectory() as directory:
            source = self.source(directory)
            with self.assertRaisesRegex(ValueError, "recordings not found"):
                list(iter_exid(source, ["99"]))
            with self.assertRaisesRegex(ValueError, "split_by"):
                list(iter_exid(source, split_by="random_window"))

    def test_event_sampling_rebuilds_only_current_map_and_actor_context(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = list(iter_exid(self.source(directory, photograph=True, ramp=True), sampling="events"))
        self.assertEqual({row["root_id"] for row in rows}, {"exid:00:track:0"})
        self.assertEqual({row["metadata"]["event_id"] for row in rows}, {"exid:00:0:50:merge"})
        selected = {row["metadata"]["event_phase"]: row for row in rows}
        expected = {"approach": (40, "100"), "transition": (50, "101"), "settling": (60, "101")}
        self.assertEqual(set(selected), set(expected))
        for phase, (frame, lane) in expected.items():
            row = selected[phase]
            meta = row["metadata"]
            self.assertEqual((meta["frame"], meta["current_lanelet_id"]), (frame, lane))
            self.assertEqual(meta["route_lanelet_ids"], [lane])
            self.assertFalse(meta["future_measurements_used"])
            self.assertTrue(meta["longitudinal_coverage_required"])
            observation = deserialize_observation(row["observation"])
            self.assertAlmostEqual(observation.obstacles[0].x, 20. - (frame - 50) * .08, delta=.005)

    def test_event_sampling_requires_recording_visibility(self):
        with tempfile.TemporaryDirectory() as directory:
            stats = {}
            self.assertEqual(list(iter_exid(self.source(directory), sampling="events", stats=stats)), [])
        self.assertEqual(stats["skip_reasons"], {"missing_or_invalid_recording_visibility": 1})

    def test_augmented_tracks_preserve_parent_and_move_the_current_observation(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs/b1_cpu.yaml")
        zero = PerturbationSettings(longitudinal_m=0, lateral_m=0, heading_rad=0)
        settings = PerturbationSettings(variants_per_sample=6, longitudinal_m=.1, lateral_m=.1, heading_rad=0)
        with tempfile.TemporaryDirectory() as directory:
            source = self.source(directory, photograph=True)
            parent = next(iter_exid(source, sampling="events", max_samples_per_recording=1))
            parent["split"] = "train"
            variant = next(augment_exid(source, [parent], settings=zero, config=config))
            variants = list(augment_exid(source, [parent], settings=settings, config=config))
            self.assertEqual(variants, list(augment_exid(source, [parent], settings=settings, config=config)))
            with self.assertRaisesRegex(ValueError, "assigned to train"):
                list(augment_exid(source, [{**parent, "split": "test"}], settings=zero, config=config))
        for field in ("source", "recording_id", "split", "group_id", "root_id"):
            self.assertEqual(variant[field], parent[field])
        self.assertEqual(variant["parent_sample_id"], parent["sample_id"])
        self.assertNotEqual(variant["sample_id"], parent["sample_id"])
        self.assertEqual(variant["observation"], parent["observation"])
        nonzero = [item for item in variants if item["observation"] != parent["observation"]]
        self.assertTrue(nonzero)
        for item in nonzero:
            meta = item["metadata"]
            self.assertNotEqual(meta["recorded_world_pose_xy_m"], meta["perturbed_world_pose_xy_m"])
            self.assertNotEqual(item["observation"]["obstacles"], parent["observation"]["obstacles"])
            self.assertTrue(meta["longitudinal_coverage_required"])
            self.assertEqual(item["observation"]["sim_time_s"], parent["observation"]["sim_time_s"])
            self.assertEqual(meta["route_lanelet_ids"], parent["metadata"]["route_lanelet_ids"])


if __name__ == "__main__":
    unittest.main()
