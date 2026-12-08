"""Small ZIP fixtures check highD coordinate and causal-context semantics."""

import csv
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from scripts.b1_planner import load_b1_config  # Add the project source path.
from highway_mppi.data.highd import augment_highd, iter_highd
from highway_mppi.data.perturbation import PerturbationSettings


def _csv(fields, rows):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def _fixture(path, *, future_shift=0., missing_velocity=False, frames=2):
    metadata = _csv(
        ("id", "frameRate", "locationId", "duration", "upperLaneMarkings", "lowerLaneMarkings"),
        [{"id": 1, "frameRate": 25, "locationId": 7, "duration": frames / 25.,
          "upperLaneMarkings": "10;14;18", "lowerLaneMarkings": "24;28;32"}],
    )
    tracks = ((1, "Car", 1, 100., 12., 4., 2., -20., .4),
              (2, "Truck", 1, 80., 16., 10., 2.5, -18., 0.),
              (3, "Car", 2, 100., 26., 4., 2., 20., -.2),
              (4, "Truck", 2, 125., 30., 9., 2.5, 18., 0.))
    static = _csv(("id", "class", "drivingDirection", "initialFrame", "finalFrame", "minTTC"),
                  [{"id": track[0], "class": track[1], "drivingDirection": track[2],
                    "initialFrame": 1, "finalFrame": frames, "minTTC": -1} for track in tracks])
    fields = ["frame", "id", "x", "y", "width", "height", "xVelocity", "yVelocity",
              "frontSightDistance", "backSightDistance", "ttc"]
    if missing_velocity:
        fields.remove("yVelocity")
    if frames > 2:
        fields.extend(("laneId", "dhw", "precedingId", "precedingXVelocity", "leftAlongsideId", "rightAlongsideId"))
    rows = []
    for track_id, _, _, x, y, length, width, vx, vy in tracks:
        for frame in range(1, frames + 1):
            row = {"frame": frame, "id": track_id,
                   "x": x - length / 2 + (future_shift if frame == 2 else 0.),
                   "y": y - width / 2, "width": length, "height": width,
                   "xVelocity": vx + (future_shift if frame == 2 else 0.), "yVelocity": vy,
                   "frontSightDistance": 200., "backSightDistance": 200., "ttc": 0}
            if frames > 2:
                elapsed = (frame - 1) / 25.
                row["x"] += vx * elapsed
                row["y"] += vy * elapsed
                row.update(laneId=1 if track_id in (1, 3) else 2, leftAlongsideId=0, rightAlongsideId=0,
                           precedingId=2 if track_id == 1 else 0, dhw=17. if track_id == 1 else 0.,
                           precedingXVelocity=-19. + max(0., min(5., (frame - 10) * .4)) if track_id == 1 else 0.)
            rows.append({key: value for key, value in row.items() if key in fields})
    entries = {"data/01_recordingMeta.csv": metadata,
               "data/01_tracksMeta.csv": static,
               "data/01_tracks.csv": _csv(fields, rows)}
    with ZipFile(path, "w") as archive:
        for name, value in entries.items():
            archive.writestr(name, value)


class HighDImportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.source = self.directory / "highD.zip"
        _fixture(self.source)

    def records(self, **options):
        return list(iter_highd(self.source, ["1"], stride_frames=1,
                               max_samples_per_recording=10, **options))

    def test_both_driving_directions_have_forward_x_and_driving_left_y(self):
        rows = self.records()
        self.assertEqual(len(rows), 4)
        first = {row["metadata"]["ego_track_id"]: row
                 for row in rows if row["metadata"]["frame"] == 1}
        for ego_id, expected_y, expected_x, expected_road in (
                (1, 4., 20., (-2., 6.)), (3, -4., 25., (-6., 2.))):
            with self.subTest(ego_id=ego_id):
                row, obs = first[ego_id], first[ego_id]["observation"]
                self.assertEqual(obs["state"][:2], [0., 0.])
                self.assertGreater(obs["state"][3], 19.9)
                self.assertEqual(len(obs["obstacles"]), 1)
                neighbor = obs["obstacles"][0]
                self.assertEqual(neighbor["x"], expected_x)
                self.assertEqual(neighbor["y"], expected_y)
                self.assertEqual(neighbor["vx"], 18.)
                self.assertEqual(neighbor["width"], 2.5)
                self.assertGreater(neighbor["length"], 8.)
                self.assertEqual((obs["road"]["y_min"], obs["road"]["y_max"]), expected_road)
                self.assertEqual(obs["road"]["lane_width"], 4.)
                self.assertEqual(obs["route"]["points"][0][1], 0.)
                self.assertEqual(row["group_id"], "highd:recording:01")
                self.assertFalse(row["metadata"]["future_information_used"])
                self.assertFalse(row["metadata"]["human_control_labels_available"])
                self.assertEqual(obs["state"][4:], [0., 0., 0.])
                self.assertIn("unobserved_zero", row["metadata"]["state_approximations"].values())
                json.dumps(row, allow_nan=False)

    def test_timestamp_units_and_unique_sample_ids(self):
        rows = self.records()
        self.assertEqual(len({row["sample_id"] for row in rows}), len(rows))
        for row in rows:
            self.assertEqual(row["observation"]["sim_time_s"], (row["metadata"]["frame"] - 1) / 25.)
            self.assertEqual(row["recording_id"], "01")
            self.assertEqual(row["source"], "highd")
            self.assertEqual(row["location_id"], "7")
            self.assertEqual(row["observation"]["target_speed_m_s"], row["observation"]["state"][3])

    def test_radius_and_neighbor_cap_have_explicit_quality_flags(self):
        for row in self.records(max_neighbors=0):
            self.assertEqual(len(row["observation"]["obstacles"]), 0)
            self.assertTrue(row["metadata"]["neighbors_truncated"])
        for row in self.records(neighbor_radius_m=15.):
            self.assertEqual(len(row["observation"]["obstacles"]), 0)
            self.assertFalse(row["metadata"]["neighbors_truncated"])

    def test_future_rows_do_not_change_a_current_scene(self):
        first = list(iter_highd(self.source, ["01"], stride_frames=1,
                               max_samples_per_recording=1, seed=31))
        altered = self.directory / "altered.zip"
        _fixture(altered, future_shift=1000.)
        second = list(iter_highd(altered, ["01"], stride_frames=1,
                                max_samples_per_recording=1, seed=31))
        self.assertEqual(first, second)

    def test_frame_cap_and_location_grouping_are_deterministic(self):
        stats = {}
        options = {"stride_frames": 1, "max_samples_per_recording": 1,
                   "split_by": "location", "seed": 4}
        first = list(iter_highd(self.source, stats=stats, **options))
        second = list(iter_highd(self.source, **options))
        self.assertEqual(first, second)
        self.assertEqual(first[0]["group_id"], "highd:location:7")
        self.assertEqual(stats["frames_selected"], 1)
        self.assertEqual(stats["selected_frame_rows_retained"], 4)
        self.assertEqual(stats["track_rows_scanned"], 8)
        self.assertEqual(stats["samples_emitted"], 1)

    def test_extracted_directory_matches_zip(self):
        extracted = self.directory / "extracted"
        with ZipFile(self.source) as archive:
            archive.extractall(extracted)
        zipped = self.records()
        directory_rows = list(iter_highd(extracted, ["01"], stride_frames=1,
                                        max_samples_per_recording=10))
        self.assertEqual(zipped, directory_rows)

    def test_missing_required_header_fails_with_context(self):
        malformed = self.directory / "malformed.zip"
        _fixture(malformed, missing_velocity=True)
        with self.assertRaisesRegex(ValueError, "missing required columns.*yVelocity"):
            list(iter_highd(malformed, stride_frames=1, max_samples_per_recording=1))

    def test_event_frames_share_anchor_root_and_keep_present_observation(self):
        _fixture(self.source, frames=35)
        options = dict(sampling="events", event_spacing_s=.12, event_offsets_s=(-.08, 0., .08),
                       stride_frames=9, max_samples_per_recording=30, seed=7)
        stats = {}
        rows = list(iter_highd(self.source, stats=stats, **options))
        self.assertEqual(rows, list(iter_highd(self.source, **options)))
        braking = [row for row in rows if row["metadata"]["event_kind"] == "lead_braking"]
        self.assertEqual({row["metadata"]["event_phase"] for row in braking}, {"before", "at", "after"})
        self.assertEqual(len({row["root_id"] for row in braking}), 1)
        self.assertIn("cruise", {row["metadata"]["event_kind"] for row in rows})
        self.assertEqual(stats["event_anchors_detected"]["lead_braking"], 1)
        by_id = {row["sample_id"]: row["observation"] for row in
                 iter_highd(self.source, stride_frames=1, max_samples_per_recording=100)}
        for row in braking:
            self.assertEqual(row["observation"], by_id[row["sample_id"]])

    def test_perturbation_replays_from_raw_and_preserves_parent_lineage(self):
        _fixture(self.source, frames=65)
        options = dict(sampling="events", event_offsets_s=(0.,), stride_frames=8, max_samples_per_recording=30)
        parent = next(row for row in iter_highd(self.source, **options)
                      if row["metadata"]["event_kind"] == "lead_braking")
        parent["split"] = "train"
        config = load_b1_config()
        settings = PerturbationSettings(variants_per_sample=10, half_window_s=.4,
                                        longitudinal_m=.1, lateral_m=.1, heading_rad=.002)
        stats = {}
        children = list(augment_highd(self.source, [parent], settings=settings, config=config, stats=stats))
        self.assertEqual(children, list(augment_highd(self.source, [parent], settings=settings, config=config)))
        self.assertLessEqual(len(children), settings.variants_per_sample)
        forward = next(row for row in children if row["metadata"]["perturbation"]["kind"] == "short_gap")
        for child in children:
            self.assertEqual(child["parent_sample_id"], parent["sample_id"])
            self.assertEqual(child["observation"]["sim_time_s"], parent["observation"]["sim_time_s"])
            for key in ("split", "group_id", "root_id", "source", "recording_id"):
                self.assertEqual(child[key], parent[key])
        self.assertEqual(stats["augmentation_attempted"], settings.variants_per_sample)
        self.assertLess(forward["metadata"]["front_visible_m"], parent["metadata"]["front_visible_m"])
        self.assertLess(forward["observation"]["obstacles"][0]["x"], parent["observation"]["obstacles"][0]["x"])
        self.assertEqual(forward["observation"]["target_speed_m_s"], parent["observation"]["target_speed_m_s"])
        self.assertEqual(list(augment_highd(self.source, [{**parent, "split": "dev"}],
                                            settings=settings, config=config)), [])
        zeros = PerturbationSettings(half_window_s=.3, longitudinal_m=0., lateral_m=0., heading_rad=0.)
        [zero] = augment_highd(self.source, [parent], settings=zeros, config=config)
        self.assertEqual(zero["observation"], parent["observation"])

    def test_augmentation_rejects_missing_raw_window(self):
        parent = next(row for row in self.records() if row["metadata"]["frame"] == 1)
        parent["split"] = "train"
        stats = {}
        self.assertEqual(list(augment_highd(self.source, [parent], settings=PerturbationSettings(),
                                            config=load_b1_config(), stats=stats)), [])
        self.assertEqual(stats["augmentation_skip_reasons"], {"missing_ego_window": 1})


if __name__ == "__main__":
    unittest.main()
