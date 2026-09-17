"""Tests for the CPU-only DACI statistics reproduction pipeline."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from daci.statistics import InputValidationError, main, run_analysis
from daci.common import sha256


FEATURES = ("Roof", "Chimney", "Window")
DETECTORS = ("frcn", "ppyoloe", "rtdetr")
CLASS_IDS = {"Chimney": 0, "Roof": 1, "Window": 2}


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def _bbox_payload(counts: dict[str, int], n_images: int) -> dict[str, list[list[float]]]:
    """Create a legacy bbox mapping with every image represented, including empties."""
    payload: dict[str, list[list[float]]] = {
        f"image_{index:02d}.jpg": [] for index in range(n_images)
    }
    for feature, count in counts.items():
        for index in range(count):
            payload[f"image_{index % n_images:02d}.jpg"].append(
                [CLASS_IDS[feature], 0.9, 1.0, 2.0, 20.0, 30.0]
            )
    return payload


def _image_keys(n_images: int) -> list[str]:
    return [f"image_{index:02d}.jpg" for index in range(n_images)]


class StatisticsFixture:
    """A self-contained 13-village legacy-artifact fixture."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.bbox_dir = root / "bbox"
        self.f1_dir = root / "f1"
        self.manifest = root / "manifest.json"
        self.output = root / "output"
        self._write_inputs()

    def _write_inputs(self) -> None:
        villages = []
        for index in range(13):
            villages.append(
                {
                    "folder": f"village_{index:02d}",
                    "name": "Hetu Ala" if index == 0 else f"Village {index:02d}",
                    "region": "Test region",
                    "n_buildings": 10 + index,
                    "n_images": 4,
                    "expected_image_keys": _image_keys(4),
                }
            )
        manifest = {
            "models": {
                "frcn": {"name": "Faster R-CNN"},
                "ppyoloe": {"name": "PP-YOLOE+"},
                "rtdetr": {"name": "RT-DETR"},
            },
            "villages": villages,
            "ruins": {
                "folder": "ruins",
                "name": "Hetu Ala Ruins",
                "n_images": 4,
                "expected_image_keys": _image_keys(4),
            },
            "thresholds": {"confidence": 0.5, "iou": 0.5, "L1": 0.5, "L2": 0.1, "L3": 0.7},
        }
        _write_json(self.manifest, manifest)

        for detector_index, detector in enumerate(DETECTORS):
            for village_index, village in enumerate(villages):
                counts = {
                    "Roof": 1 + ((village_index + detector_index) % 4),
                    "Chimney": 2 + ((2 * village_index + detector_index) % 5),
                    "Window": 1 + ((3 * village_index + detector_index) % 6),
                }
                _write_json(
                    self.bbox_dir / f"{detector}__{village['folder']}.json",
                    _bbox_payload(counts, village["n_images"]),
                )
            _write_json(
                self.bbox_dir / f"{detector}__ruins.json",
                _bbox_payload({"Roof": 2, "Chimney": 5 + detector_index, "Window": 3}, 4),
            )
            per_class = {
                feature: {"F1": 0.70 + 0.02 * index + 0.01 * detector_index}
                for index, feature in enumerate(FEATURES)
            }
            _write_json(
                self.f1_dir / detector / "per_class_f1.json",
                {
                    "detector": detector,
                    "detector_name": manifest["models"][detector]["name"],
                    "conf_thresh": 0.5,
                    "iou_thresh": 0.5,
                    "per_class": per_class,
                },
            )


class RunAnalysisTests(unittest.TestCase):
    def _add_provenance(self) -> None:
        """Attach a coherent lightweight provenance chain to the fixture."""
        weights = "a" * 64
        split = "b" * 64
        for path in self.fixture.bbox_dir.glob("*.json"):
            if path.name.endswith(".meta.json"):
                continue
            _write_json(path.with_suffix(".meta.json"), {
                "model": path.name.split("__", 1)[0],
                "predictions_sha256": sha256(path),
                "weights_sha256": weights,
            })
        for detector in DETECTORS:
            f1_path = self.fixture.f1_dir / detector / "per_class_f1.json"
            predictions = self.fixture.f1_dir / detector / "predictions.json"
            _write_json(predictions, {"images": _image_keys(4)})
            _write_json(predictions.with_name("predictions.meta.json"), {
                "model": detector, "mode": "test", "split": "test",
                "n_images": 4, "limit": None,
                "predictions_sha256": sha256(predictions),
                "weights_sha256": weights,
                "split_sha256": split,
            })
            value = json.loads(f1_path.read_text(encoding="utf-8"))
            value.update({
                "source_predictions_sha256": sha256(predictions),
                "source_weights_sha256": weights,
                "source_split_sha256": split,
            })
            _write_json(f1_path, value)

    def test_known_provenance_sidecars_are_not_extra_bbox_inputs(self):
        _write_json(self.fixture.bbox_dir / 'frcn__village_00.meta.json', {'model': 'frcn'})
        self.assertIn('comparison', self._run())

    def setUp(self) -> None:
        # Keep fixtures inside the writable repository during sandboxed test runs.
        self.temp_dir = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.fixture = StatisticsFixture(Path(self.temp_dir.name))

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _run(self, **kwargs: object) -> dict[str, object]:
        return run_analysis(
            bbox_dir=self.fixture.bbox_dir,
            f1_dir=self.fixture.f1_dir,
            manifest_path=self.fixture.manifest,
            output_dir=self.fixture.output,
            **kwargs,
        )

    def test_writes_complete_auditable_statistics_outputs(self) -> None:
        result = self._run()

        self.assertEqual(set(result["detectors"]), set(DETECTORS))
        self.assertFalse(result["certification"]["scientific_validity"]["independence_claim_supported"])
        self.assertEqual(result["certification"]["scientific_validity"]["status"], "not_independently_validated")
        leakage_notice = result["certification"]["scientific_validity"]["known_historical_leakage"]
        self.assertEqual(leakage_notice["status"], "not_supplied")
        self.assertNotIn("exact_cross_split_duplicate_jpeg_groups", leakage_notice)
        self.assertIn("all_18", result["comparison"]["top_overlap"])
        self.assertEqual(set(result["comparison"]["hetu_ala_table14"]), set(DETECTORS))

        for detector in DETECTORS:
            detector_dir = self.fixture.output / detector
            self.assertTrue((detector_dir / f"village_counts_{detector}.json").is_file())
            self.assertTrue((detector_dir / "ewm_weights.csv").is_file())
            self.assertTrue((detector_dir / "masi_table.csv").is_file())
            tau_path = detector_dir / "l1_kendall_tau.csv"
            self.assertTrue(tau_path.is_file())
            with tau_path.open(newline="", encoding="utf-8") as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 6)

            detector_result = result["detectors"][detector]
            self.assertAlmostEqual(sum(detector_result["ewm_weights"].values()), 1.0)
            self.assertEqual(len(detector_result["schemes"]), 6)
            self.assertEqual(len(detector_result["villages"]), 13)

        comparison_dir = self.fixture.output / "comparison"
        for name in (
            "all_ewm_weights.csv",
            "l2_weight_spreads.json",
            "pairwise_s1.csv",
            "top_overlap.json",
            "hetu_ala_stats.json",
            "hetu_ala_table14.csv",
        ):
            self.assertTrue((comparison_dir / name).is_file(), name)
        self.assertTrue((self.fixture.output / "certification.json").is_file())
        self.assertTrue((self.fixture.output / "results.json").is_file())

        hetu = result["comparison"]["hetu_ala_stats"]["frcn"]
        self.assertIn("detections_per_image", hetu["ruins"])
        self.assertIn("images_with_one_or_more_chimneys", hetu["ruins"])
        self.assertIn("presence_rate_pct", hetu["ruins"])

        table14 = result["comparison"]["hetu_ala_table14"]["frcn"]
        self.assertEqual(table14["village"], "Hetu Ala")
        self.assertEqual(table14["s1_rank"], result["detectors"]["frcn"]["ranks"]["S1_EWM"][0])
        self.assertTrue(abs(table14["s1_z_score"]) < 10)

    def test_rejects_missing_bbox_artifact(self) -> None:
        (self.fixture.bbox_dir / "frcn__village_00.json").unlink()

        with self.assertRaisesRegex(InputValidationError, "missing bbox"):
            self._run()

    def test_strict_provenance_rejects_missing_bbox_sidecar(self) -> None:
        self._add_provenance()
        (self.fixture.bbox_dir / "frcn__village_00.meta.json").unlink()
        with self.assertRaisesRegex(InputValidationError, "bbox provenance"):
            self._run(require_provenance=True)

    def test_strict_provenance_rejects_modified_bbox(self) -> None:
        self._add_provenance()
        path = self.fixture.bbox_dir / "frcn__village_00.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        value["image_00.jpg"].append([0, 0.8, 1, 2, 3, 4])
        _write_json(path, value)
        with self.assertRaisesRegex(InputValidationError, "bbox prediction provenance"):
            self._run(require_provenance=True)

    def test_strict_provenance_rejects_f1_checkpoint_mismatch(self) -> None:
        self._add_provenance()
        path = self.fixture.f1_dir / "frcn" / "per_class_f1.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        value["source_weights_sha256"] = "c" * 64
        _write_json(path, value)
        with self.assertRaisesRegex(InputValidationError, "F1 checkpoint provenance"):
            self._run(require_provenance=True)

    def test_strict_provenance_rejects_prediction_metadata_hash_mismatch(self) -> None:
        self._add_provenance()
        path = self.fixture.f1_dir / "frcn" / "predictions.meta.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        value["predictions_sha256"] = "c" * 64
        _write_json(path, value)
        with self.assertRaisesRegex(InputValidationError, "prediction metadata hash"):
            self._run(require_provenance=True)

    def test_strict_provenance_accepts_coherent_fixture_and_uses_relative_sources(self) -> None:
        self._add_provenance()
        result = self._run(require_provenance=True)
        self.assertIn("statistical_certification", result["certification"])
        encoded = json.dumps(result)
        self.assertNotIn(str(self.fixture.root), encoded)
        self.assertIn("bbox/frcn__village_00.json", encoded)

    def test_rejects_zero_own_f1(self) -> None:
        path = self.fixture.f1_dir / "frcn" / "per_class_f1.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        value["per_class"]["Roof"]["F1"] = 0.0
        _write_json(path, value)

        with self.assertRaisesRegex(InputValidationError, "positive finite F1"):
            self._run()

    def test_rejects_own_f1_above_one(self) -> None:
        path = self.fixture.f1_dir / "frcn" / "per_class_f1.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        value["per_class"]["Roof"]["F1"] = 1.01
        _write_json(path, value)

        with self.assertRaisesRegex(InputValidationError, "in \\(0, 1\\]"):
            self._run()

    def test_rejects_out_of_range_detection_score(self) -> None:
        path = self.fixture.bbox_dir / "frcn__village_00.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        value["image_00.jpg"][0][1] = 1.01
        _write_json(path, value)

        with self.assertRaisesRegex(InputValidationError, "score must be in \\[0, 1\\]"):
            self._run()

    def test_rejects_unexpected_bbox_image_key_even_when_count_matches(self) -> None:
        path = self.fixture.bbox_dir / "frcn__village_00.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        detections = value.pop("image_00.jpg")
        value["outside_inventory.jpg"] = detections
        _write_json(path, value)

        with self.assertRaisesRegex(InputValidationError, "unexpected image key"):
            self._run()

    def test_rejects_missing_expected_bbox_image_key(self) -> None:
        path = self.fixture.bbox_dir / "frcn__village_00.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        value.pop("image_00.jpg")
        _write_json(path, value)

        with self.assertRaisesRegex(InputValidationError, "missing image key"):
            self._run()

    def test_rejects_an_all_constant_feature_matrix(self) -> None:
        manifest = json.loads(self.fixture.manifest.read_text(encoding="utf-8"))
        for village in manifest["villages"]:
            village["n_buildings"] = 1
        _write_json(self.fixture.manifest, manifest)

        for detector in DETECTORS:
            for village in manifest["villages"]:
                _write_json(
                    self.fixture.bbox_dir / f"{detector}__{village['folder']}.json",
                    _bbox_payload({"Roof": 1, "Chimney": 1, "Window": 1}, 4),
                )

        with self.assertRaisesRegex(InputValidationError, "constant"):
            self._run()

    def test_optional_reference_records_numeric_comparison(self) -> None:
        baseline = self._run()
        reference = self.fixture.root / "reference.json"
        _write_json(
            reference,
            {
                "tolerance": 1e-12,
                "expected": {
                    "comparison": {
                        "l2": {
                            "max_weight_spread": baseline["comparison"]["l2"]["max_weight_spread"]
                        }
                    }
                },
            },
        )

        result = self._run(reference_path=reference)

        self.assertTrue(result["reference_comparison"]["passed"])
        self.assertEqual(result["reference_comparison"]["mismatches"], [])
        self.assertEqual(result["reference_comparison"]["reference_path"], "reference/reference.json")
        self.assertTrue((self.fixture.output / "reference_comparison.json").is_file())

    def test_main_returns_nonzero_for_failed_certification_or_reference(self) -> None:
        failed_reference = self.fixture.root / "failed_reference.json"
        _write_json(
            failed_reference,
            {"expected": {"comparison": {"l2": {"max_weight_spread": 99.0}}}},
        )
        arguments = [
            "--bbox-dir", str(self.fixture.bbox_dir),
            "--f1-dir", str(self.fixture.f1_dir),
            "--manifest", str(self.fixture.manifest),
            "--output", str(self.fixture.output),
            "--reference", str(failed_reference),
        ]
        self.assertEqual(main(arguments), 1)

        manifest = json.loads(self.fixture.manifest.read_text(encoding="utf-8"))
        manifest["thresholds"]["L1"] = 2.0
        _write_json(self.fixture.manifest, manifest)
        arguments = arguments[:-2]
        self.assertEqual(main(arguments), 1)


if __name__ == "__main__":
    unittest.main()
