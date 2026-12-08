"""Dataset integrity, grouped splits and weighted transfer-learning contracts."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile

import numpy as np

from highway_mppi.data.common import (
    RawSource, assign_split, dataset_digest, deserialize_observation, partition_records,
    read_dataset, save_config, serialize_observation, validate_records, write_dataset,
)
from highway_mppi.learned import (
    LearnedProposal, _loss_gradient, _minibatch_loss_gradient, config_fingerprint,
    encode_observation, train_proposal,
)
from highway_mppi.modes import mode_centers
from highway_mppi.types import GoalRegion, Observation, Obstacle, Road, Route
from scripts.b1_planner import load_b1_config


def observation(speed=12.0):
    return Observation(np.array([10., .1, .01, speed, .05, .01, .02]),
        Road(-5.25, 5.25, 3.5, ((-50., -5.25, 5.25), (250., -5.25, 5.25))),
        (Obstacle(45., .2, 4.5, 1.8, vx=7., actor_id="npc"),),
        .5, 14., 200., Route(((-50., 0.), (250., 0.))),
        GoalRegion(195., 205., -1.5, 1.5))


def record(sample=0, *, group=0, source="synthetic", split=None):
    value = {"sample_id": f"{source}:sample:{sample}", "source": source,
        "group_id": f"{source}:group:{group}", "scene_id": f"{source}:scene:{sample // 2}",
        "observation": serialize_observation(observation(10. + sample)),
        "metadata": {"recording": f"recording-{group}", "future_layout_is_not_a_feature": True}}
    if split is not None:
        value["split"] = split
    if source in ("highd", "exid"):
        value.update(recording_id=str(group).zfill(2), location_id="1")
    return value


class RawSourceTests(unittest.TestCase):
    def test_zip_and_directory_read_identical_bom_csv_and_binary(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw"
            (raw / "nested").mkdir(parents=True)
            content = b"\xef\xbb\xbfframe,x,y\r\n1,2,3\r\n"
            (raw / "nested" / "tracks.csv").write_bytes(content)
            (raw / "metadata.bin").write_bytes(b"\x00\x01raw")
            archive = root / "data.zip"
            with zipfile.ZipFile(archive, "w") as stream:
                stream.writestr("nested/", b"")
                stream.writestr("nested/tracks.csv", content)
                stream.writestr("metadata.bin", b"\x00\x01raw")
            for source_path in (raw, archive):
                with self.subTest(source=source_path.name), RawSource(source_path) as source:
                    self.assertEqual(source.names(), ["metadata.bin", "nested/tracks.csv"])
                    with source.open_text("nested/tracks.csv") as stream:
                        self.assertEqual(stream.readline().strip(), "frame,x,y")
                        self.assertEqual(stream.readline().strip(), "1,2,3")
                    self.assertEqual(source.read_bytes("metadata.bin"), b"\x00\x01raw")
            self.assertEqual((raw / "nested" / "tracks.csv").read_bytes(), content)

    def test_directory_traversal_and_symlink_escape_are_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw"
            raw.mkdir()
            outside = root / "outside.csv"
            outside.write_text("private raw data", encoding="utf-8")
            (raw / "escape.csv").symlink_to(outside)
            with RawSource(raw) as source:
                for name in ("../outside.csv", str(outside), "escape.csv"):
                    with self.subTest(name=name):
                        with self.assertRaisesRegex(ValueError, "escapes"):
                            source.read_bytes(name)
                        with self.assertRaisesRegex(ValueError, "escapes"):
                            with source.open_text(name):
                                self.fail("traversal was opened")
            self.assertEqual(outside.read_text(), "private raw data")

    def test_zip_requires_context_and_closes_after_reader_failure(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "data.zip"
            with zipfile.ZipFile(path, "w") as stream:
                stream.writestr("tracks.csv", "frame,x\n1,2\n")
            source = RawSource(path)
            with self.assertRaisesRegex(RuntimeError, "context manager"):
                source.names()
            with self.assertRaisesRegex(RuntimeError, "reader failed"):
                with source:
                    with source.open_text("tracks.csv") as stream:
                        self.assertEqual(stream.readline().strip(), "frame,x")
                        raise RuntimeError("reader failed")
            self.assertIsNone(source.archive)
            with self.assertRaisesRegex(RuntimeError, "context manager"):
                source.read_bytes("tracks.csv")


class DatasetIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.config = load_b1_config(cpu_kernel="numpy")

    def test_roundtrip_preserves_observation_config_and_source_provenance(self):
        rows = [record(0, group=1, split="train"), record(1, group=1, split="train"),
                record(2, group=2, source="highd", split="dev"),
                record(3, group=3, source="exid", split="test")]
        with TemporaryDirectory() as directory:
            output = Path(directory) / "dataset"
            manifest = write_dataset(output, rows, self.config, manifest={"generator": "fixture-v1"})
            loaded, observations, config = read_dataset(output, allow_legacy=False)
            self.assertEqual(loaded, json.loads(json.dumps(rows)))
            self.assertEqual(config_fingerprint(config), config_fingerprint(self.config))
            self.assertEqual(manifest["observations_sha256"], dataset_digest(rows))
            self.assertEqual(manifest["sources"], {"synthetic": 2, "highd": 1, "exid": 1})
            self.assertEqual(manifest["split_counts"], {"train": 2, "dev": 1, "test": 1})
            self.assertEqual(manifest["generator"], "fixture-v1")
            for expected, actual in zip(rows, observations):
                self.assertEqual(serialize_observation(actual), expected["observation"])
            before = (output / "observations.jsonl").read_bytes()
            with self.assertRaises(FileExistsError):
                write_dataset(output, rows, self.config)
            self.assertEqual((output / "observations.jsonl").read_bytes(), before)

    def test_observation_and_config_tampering_are_detected(self):
        with TemporaryDirectory() as directory:
            for kind in ("observations", "config"):
                output = Path(directory) / kind
                write_dataset(output, [record(split="train")], self.config)
                if kind == "observations":
                    row = record(split="train")
                    row["observation"]["state"][3] += 1.0
                    (output / "observations.jsonl").write_text(json.dumps(row) + "\n")
                else:
                    altered = replace(self.config, costs=replace(self.config.costs, speed=99.))
                    save_config(output / "planner_config.yaml", altered)
                with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "manifest"):
                    read_dataset(output)

    def test_unsupported_manifest_schema_cannot_bypass_integrity_check(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "dataset"
            write_dataset(output, [record(split="train")], self.config)
            path = output / "manifest.json"
            manifest = json.loads(path.read_text())
            manifest["schema_version"] = 999
            manifest["observations_sha256"] = "tampered"
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "schema"):
                read_dataset(output)

    def test_duplicate_sample_and_cross_split_group_are_rejected(self):
        cases = ([record(0), record(0)],
                 [record(0, group=7, split="train"), record(1, group=7, split="test")])
        for rows, message in zip(cases, ("duplicate sample_id", "group leaks")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                validate_records(rows)
        invalid = record()
        invalid["observation"]["future_actor_states"] = []
        with self.assertRaisesRegex(ValueError, "fields differ"):
            validate_records([invalid])

    def test_partition_is_stable_for_order_subsets_and_entire_recordings(self):
        rows = [record(index, group=index // 3, source="exid") for index in range(36)]
        first = partition_records(rows, seed=55)
        reordered = partition_records(list(reversed(rows)), seed=55)
        subset = partition_records(rows[::4], seed=55)
        expected = {row["sample_id"]: row["split"] for row in first}
        for row in reordered + subset:
            self.assertEqual(row["split"], expected[row["sample_id"]])
            self.assertEqual(row["split"], assign_split(row["group_id"], seed=55))
        self.assertTrue(all("split" not in row for row in rows))
        for group in {row["group_id"] for row in first}:
            self.assertEqual(len({row["split"] for row in first if row["group_id"] == group}), 1)
        overrides = partition_records(rows, seed=55, split_map={"exid:group:0": "dev"})
        self.assertEqual({row["split"] for row in overrides if row["group_id"] == "exid:group:0"}, {"dev"})


class WeightedTransferTests(unittest.TestCase):
    def setUp(self):
        self.config = load_b1_config(cpu_kernel="numpy")

    def data(self):
        observations = [observation(speed) for speed in (8., 10., 12., 14., 16., 18.)]
        lower = [self.config.vehicle.ax_min_m_s2, -self.config.vehicle.steering_rate_max_rad_s]
        upper = [self.config.vehicle.ax_max_m_s2, self.config.vehicle.steering_rate_max_rad_s]
        targets = np.clip(np.asarray([mode_centers(row, self.config) for row in observations])
                          + np.array([.2, .005]), lower, upper)
        return observations, targets, np.ones((len(observations), 4), dtype=bool)

    def test_weighted_gradient_matches_finite_difference_and_zero_weight_is_inert(self):
        prediction = np.arange(12, dtype=float).reshape(3, 4) / 10
        target = np.flip(prediction, axis=1) + .1
        mask = np.array([[1., 0., 1., 1.], [1., 1., 1., 1.], [1., 1., 0., 1.]])
        importance = np.array([0., .25, 2.])
        units = np.array([2., 3., 4., 5.])
        loss, gradient = _loss_gradient(prediction, target, mask, units, importance)
        for row, column in np.ndindex(prediction.shape):
            plus, minus = prediction.copy(), prediction.copy()
            plus[row, column] += 1e-6
            minus[row, column] -= 1e-6
            numerical = (_loss_gradient(plus, target, mask, units, importance)[0]
                         - _loss_gradient(minus, target, mask, units, importance)[0]) / 2e-6
            self.assertAlmostEqual(gradient[row, column], numerical, places=8)
        np.testing.assert_array_equal(gradient[0], np.zeros(4))
        scaled_loss, scaled_gradient = _loss_gradient(prediction, target, mask, units, importance * 7)
        self.assertAlmostEqual(loss, scaled_loss)
        np.testing.assert_allclose(gradient, scaled_gradient, rtol=1e-14, atol=1e-14)
        with self.assertRaisesRegex(ValueError, "no valid teacher labels"):
            _loss_gradient(prediction, target, mask, units, np.zeros(3))

    def test_zero_weight_source_does_not_change_normalization_or_fit(self):
        observations, targets, valid = self.data()
        weights = np.array([.25, 2., 1., 1., 0., 1.])
        altered = list(observations)
        altered[4] = observation(250.)
        changed_targets = targets.copy()
        changed_targets[4] = [-6., .4]
        with TemporaryDirectory() as directory:
            paths = [Path(directory) / f"model-{index}.npz" for index in range(2)]
            for path, samples, labels in zip(paths, (observations, altered), (targets, changed_targets)):
                train_proposal(samples, labels, valid, self.config, [0, 1, 4], [2, 3], path,
                               epochs=3, hidden=8, sample_weights=weights, batch_size=8, weight_decay=0)
            models = [LearnedProposal.load(path, self.config) for path in paths]
            features = np.asarray([encode_observation(observations[index], self.config)
                                   for index in (0, 1)])
            expected = (features[0] + 8 * features[1]) / 9
            np.testing.assert_allclose(models[0].feature_mean, expected, atol=1e-14, rtol=1e-14)
            np.testing.assert_array_equal(models[0].feature_mean, models[1].feature_mean)
            np.testing.assert_array_equal(models[0].feature_scale, models[1].feature_scale)
            for key in models[0].parameters:
                np.testing.assert_allclose(models[0].parameters[key], models[1].parameters[key],
                                           atol=1e-12, rtol=1e-12)

    def test_single_sample_batches_preserve_global_source_weighted_gradient(self):
        prediction = np.array([[.2, .3, .4], [.2, .3, .4]])
        target = np.zeros_like(prediction)
        mask = np.array([[1., 1., 0.], [1., 0., 1.]])
        importance = np.array([.1, .9])
        units = np.array([2., 3., 4.])
        total_mass = float(np.sum(mask * importance[:, None]))
        full_loss, full_gradient = _loss_gradient(prediction, target, mask, units, importance)
        batch_losses, batch_gradients = [], []
        for index in range(2):
            loss, gradient = _minibatch_loss_gradient(
                prediction[index:index + 1], target[index:index + 1], mask[index:index + 1],
                units, importance[index:index + 1], total_mass, 2)
            batch_losses.append(loss)
            batch_gradients.append(gradient[0])
        self.assertAlmostEqual(np.mean(batch_losses), full_loss)
        # A uniform single-row batch occurs with probability 1/N. Restoring
        # each row to its dataset position and averaging gives the full loss
        # derivative; the shared first coordinate retains the 9:1 weight ratio.
        np.testing.assert_allclose(np.asarray(batch_gradients) / 2, full_gradient,
                                   atol=1e-15, rtol=1e-14)
        self.assertAlmostEqual(batch_gradients[1][0] / batch_gradients[0][0], 9.)
        loss, gradient = _minibatch_loss_gradient(
            prediction, target, mask, units, importance, total_mass, 2)
        self.assertAlmostEqual(loss, full_loss)
        np.testing.assert_allclose(gradient, full_gradient, atol=1e-15, rtol=1e-14)

    def test_invalid_weights_and_unweighted_splits_are_rejected(self):
        observations, targets, valid = self.data()
        cases = (np.ones(5), np.array([1, 1, 1, 1, -1, 1]),
                 np.array([1, 1, 1, 1, np.nan, 1]),
                 np.array([0, 0, 1, 1, 1, 1]), np.array([1, 1, 0, 0, 1, 1]))
        with TemporaryDirectory() as directory:
            for index, weights in enumerate(cases):
                path = Path(directory) / f"bad-{index}.npz"
                with self.subTest(weights=weights.tolist()), self.assertRaisesRegex(ValueError, "weight"):
                    train_proposal(observations, targets, valid, self.config, [0, 1], [2, 3], path,
                                   epochs=1, hidden=8, sample_weights=weights)
                self.assertFalse(path.exists())

    def test_finetuning_preserves_pretrained_normalization_hash_and_model_contract(self):
        observations, targets, valid = self.data()
        with TemporaryDirectory() as directory:
            initial = Path(directory) / "initial.npz"
            train_proposal(observations, targets, valid, self.config, [0, 1], [2, 3], initial,
                           epochs=2, hidden=8)
            pretrained = LearnedProposal.load(initial, self.config)
            original_bytes = initial.read_bytes()
            shifted = [replace(row, state=row.state + np.array([0, 0, 0, 10., 0, 0, 0]))
                       for row in observations]
            path = Path(directory) / "finetuned.npz"
            provenance = {"sources": {"highd": 2, "exid": 2}, "config_sha256": "untrusted-data-metadata"}
            train_proposal(shifted, targets, valid, self.config, [0, 1], [2, 3], path,
                           epochs=2, hidden=8, init_checkpoint=initial, training_metadata=provenance)
            model = LearnedProposal.load(path, self.config)
            np.testing.assert_array_equal(model.feature_mean, pretrained.feature_mean)
            np.testing.assert_array_equal(model.feature_scale, pretrained.feature_scale)
            self.assertEqual(model.metadata["normalization_origin"], "initial_checkpoint")
            self.assertEqual(model.metadata["initial_checkpoint_sha256"],
                             hashlib.sha256(original_bytes).hexdigest())
            self.assertEqual(model.metadata["training_data"], provenance)
            self.assertEqual(model.metadata["config_sha256"], config_fingerprint(self.config))
            self.assertEqual(initial.read_bytes(), original_bytes)
            for kwargs, message in (({"hidden": 16}, "hidden width"),
                                    ({"config": replace(self.config,
                                        vehicle=replace(self.config.vehicle, mass_kg=2200.))}, "contract differs")):
                changed = {"config": self.config, "hidden": 8, **kwargs}
                with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, message):
                    train_proposal(observations, targets, valid, changed["config"], [0, 1], [2, 3],
                                   Path(directory) / "incompatible.npz", epochs=1,
                                   hidden=changed["hidden"], init_checkpoint=initial)

    def test_finetuning_rejects_known_pretrained_groups_and_recordings_in_holdouts(self):
        observations, targets, valid = self.data()
        old_splits = {"group_splits": {"synthetic:trained": "train", "synthetic:tuned": "dev"},
                      "recording_splits": {"highd:recording:01": "train", "exid:recording:02": "dev"}}
        with TemporaryDirectory() as directory:
            initial = Path(directory) / "initial.npz"
            train_proposal(observations, targets, valid, self.config, [0, 1], [2, 3], initial,
                           epochs=1, hidden=8, training_metadata=old_splits)
            for key, splits in old_splits.items():
                for identity, previous in splits.items():
                    holdouts = ("dev", "test") if previous == "train" else ("test",)
                    for split in holdouts:
                        path = Path(directory) / f"{key}-{previous}-{split}.npz"
                        with self.subTest(key=key, previous=previous, split=split):
                            with self.assertRaisesRegex(ValueError, f"split leaks into current {split}"):
                                train_proposal(observations, targets, valid, self.config,
                                    [0, 1], [2, 3], path, epochs=1, hidden=8,
                                    init_checkpoint=initial, training_metadata={key: {identity: split}})
                            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
