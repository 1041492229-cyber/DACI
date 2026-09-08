"""Regression tests for the paper's VOC matching and image attribution."""

import importlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


class MetricsTests(unittest.TestCase):
    def api(self):
        self.assertIsNotNone(importlib.util.find_spec("daci"), "The daci package is required")
        self.assertIsNotNone(importlib.util.find_spec("daci.metrics"),
                             "The reproducible metrics module is required")
        return importlib.import_module("daci.metrics")

    def test_iou_uses_continuous_coordinates_without_plus_one(self):
        metrics = self.api()
        self.assertEqual(metrics.compute_iou([0, 0, 1, 1], [1, 0, 2, 1]), 0)
        self.assertAlmostEqual(metrics.compute_iou([0, 0, 2, 2], [1, 0, 3, 2]), 1 / 3)

    def test_matching_sorts_scores_and_matches_each_gt_once(self):
        metrics = self.api()
        gt = {"a.jpg": [[0, 0, 0, 10, 10], [0, 4, 0, 14, 10]],
              "empty.jpg": [[2, 0, 0, 10, 10]]}
        predictions = {"a.jpg": [[0, .6, 0, 0, 10, 10],
                                  [0, .9, 2, 0, 12, 10],
                                  [1, .8, 0, 0, 10, 10]], "empty.jpg": []}
        report = metrics.evaluate_predictions(predictions, gt, "frcn")
        self.assertEqual(report["detector"], "frcn")
        chimney = report["per_class"]["Chimney"]
        self.assertEqual((chimney["TP"], chimney["FP"], chimney["FN"]), (1, 1, 1))
        overall = report["per_class"]["Overall (micro)"]
        self.assertEqual((overall["TP"], overall["FP"], overall["FN"]), (1, 2, 2))
        self.assertAlmostEqual(overall["F1"], 1 / 3)

    def test_threshold_is_inclusive_and_empty_predictions_count_as_fn(self):
        metrics = self.api()
        gt = {"a.jpg": [[1, 0, 0, 10, 10]], "b.jpg": [[2, 0, 0, 10, 10]]}
        predictions = {"a.jpg": [[1, .5, 0, 0, 10, 10]], "b.jpg": []}
        reports = metrics.threshold_ablation(predictions, gt, "rtdetr")
        self.assertEqual(set(reports), {"0.5", "0.6", "0.7"})
        self.assertEqual(reports["0.5"]["per_class"]["Roof"]["TP"], 1)
        self.assertEqual(reports["0.6"]["per_class"]["Overall (micro)"]["FN"], 2)
        self.assertEqual(reports["0.7"]["per_class"]["Overall (micro)"]["F1"], 0)

    def test_rejects_unexpected_image_keys_and_invalid_class_ids(self):
        metrics = self.api()
        with self.assertRaisesRegex(ValueError, "image"):
            metrics.evaluate_predictions({"unexpected.jpg": []}, {}, "frcn")
        with self.assertRaisesRegex(ValueError, "class"):
            metrics.evaluate_predictions({"a.jpg": [[3, .8, 0, 0, 10, 10]]},
                                         {"a.jpg": []}, "frcn")

    def test_voc_split_includes_empty_images_and_rejects_missing_files(self):
        metrics = self.api()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "labels.txt").write_text("detached chimney\ngable roof\nornamental south-facing window\n")
            (root / "test_list.txt").write_text("a.jpg a.xml\nb.jpg b.xml\n")
            (root / "a.jpg").write_bytes(b"image")
            (root / "b.jpg").write_bytes(b"image")
            (root / "a.xml").write_text("<annotation><object><name>gable roof</name><difficult>1</difficult><bndbox><xmin>1</xmin><ymin>2</ymin><xmax>5</xmax><ymax>8</ymax></bndbox></object></annotation>")
            (root / "b.xml").write_text("<annotation/>")
            images, ground_truth = metrics.read_voc_split(root, "test")
            self.assertEqual(images, [(root / "a.jpg").resolve(), (root / "b.jpg").resolve()])
            self.assertEqual(ground_truth, {"a.jpg": [[1, 1., 2., 5., 8.]], "b.jpg": []})
            (root / "b.xml").unlink()
            with self.assertRaises(FileNotFoundError):
                metrics.read_voc_split(root, "test")
            with self.assertRaisesRegex(ValueError, "split"):
                metrics.read_voc_split(root, "train")


class DetectionBatchTests(unittest.TestCase):
    def api(self):
        self.assertIsNotNone(importlib.util.find_spec("daci"), "The daci package is required")
        self.assertIsNotNone(importlib.util.find_spec("daci.detection"),
                             "The isolated detection worker is required")
        return importlib.import_module("daci.detection")

    def test_prediction_batch_uses_im_ids_instead_of_dataset_order(self):
        detection = self.api()
        root = Path(tempfile.gettempdir()).resolve()
        mapping = {7: str(root / "a.jpg"), 42: str(root / "sub" / "b.jpg")}
        result = detection.batch_predictions([42, 7], [1, 0],
                                             [[1, .001, 0, 1, 2, 3]], mapping, root)
        self.assertEqual(result, {"sub/b.jpg": [[1, .001, 0., 1., 2., 3.]], "a.jpg": []})

    def test_rejects_incomplete_or_unknown_prediction_batches(self):
        detection = self.api()
        root = Path(tempfile.gettempdir()).resolve()
        with self.assertRaisesRegex(ValueError, "count"):
            detection.batch_predictions([0], [2], [], {0: str(root / "a.jpg")}, root)
        with self.assertRaisesRegex(ValueError, "image ID"):
            detection.batch_predictions([99], [0], [], {}, root)

    def test_model_name_cannot_mislabel_configuration_provenance(self):
        detection = self.api()
        self.assertTrue(hasattr(detection, "validate_model_config"), "Model configuration validation is required")
        with self.assertRaisesRegex(ValueError, "architecture"):
            detection.validate_model_config("ppyoloe", {"architecture": "FasterRCNN", "num_classes": 3})
        with self.assertRaisesRegex(ValueError, "classes"):
            detection.validate_model_config("frcn", {"architecture": "FasterRCNN", "num_classes": 80})
        detection.validate_model_config("frcn", {"architecture": "FasterRCNN", "num_classes": 3})

    def test_collections_only_include_manifest_folders_and_enforce_counts(self):
        detection = self.api()
        self.assertTrue(hasattr(detection, "collection_images"), "Manifest collection loading is required")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for folder in ("village", "ruins", "unrelated"):
                (root / folder).mkdir()
                (root / folder / "a.jpg").write_bytes(b"image")
            manifest = {"villages": [{"folder": "village", "n_images": 1}],
                        "ruins": {"folder": "ruins", "n_images": 1}}
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest))
            images = detection.collection_images(root, path)
            self.assertEqual(images, [(root / "village/a.jpg").resolve(), (root / "ruins/a.jpg").resolve()])
            (root / "ruins" / "a.jpg").unlink()
            with self.assertRaisesRegex(ValueError, "count"):
                detection.collection_images(root, path)
            manifest["ruins"]["folder"] = "../escape"
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "relative"):
                detection.collection_images(root, path)


if __name__ == "__main__":
    unittest.main()
