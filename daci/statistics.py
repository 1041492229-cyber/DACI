"""Reproduce the paper's CPU-only village statistics and DACI checks.

The module deliberately consumes saved bounding-box JSON and saved F1 JSON
instead of importing Paddle.  It therefore makes the analysis stage auditable
without retraining or GPU inference.  It preserves the historical calculation:
per-building feature rates, Min-Max scaling, ``epsilon=1e-6`` EWM, and six
weight schemes in Roof/Chimney/Window order.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from itertools import combinations
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy.stats import kendalltau, rankdata, spearmanr

from .common import ROOT


FEATURES = ("Roof", "Chimney", "Window")
DETECTORS = ("frcn", "ppyoloe", "rtdetr")
CLASS_ID_TO_FEATURE = {0: "Chimney", 1: "Roof", 2: "Window"}
LEGACY_F1_DIRECTORIES = {
    "frcn": "FRCN_MASI",
    "ppyoloe": "PP-YOLOE_MASI",
    "rtdetr": "RT-DETR_MASI",
}
SCHEME_ORDER = (
    "S1_EWM",
    "S2_EQUAL",
    "S3_F1_PROPORTIONAL",
    "S4_F1_INVERSE",
    "S5_CHIMNEY_DOMINANT",
    "S6_CHIMNEY_REDUCED",
)
SCHEME_LABELS = {
    "S1_EWM": "S1 EWM (objective)",
    "S2_EQUAL": "S2 Equal (1/3, 1/3, 1/3)",
    "S3_F1_PROPORTIONAL": "S3 F1-Proportional (own)",
    "S4_F1_INVERSE": "S4 F1-Inverse (own)",
    "S5_CHIMNEY_DOMINANT": "S5 Chimney-Dominant (0.60)",
    "S6_CHIMNEY_REDUCED": "S6 Chimney-Reduced (0.35)",
}
EPSILON = 1e-6
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp"})


class InputValidationError(ValueError):
    """Raised when saved artifacts cannot support a reproducible analysis."""


def _archive_relative(path: Path, fallback_dir: str) -> str:
    """Return a stable archive label instead of a host-specific absolute path."""
    try:
        relative = path.resolve().relative_to(ROOT.resolve())
        # Temporary test/work directories are inside the repository but are
        # not stable archive locations; retain only canonical metadata paths.
        if relative.parts and relative.parts[0] in {"metadata", "reference"}:
            return relative.as_posix()
    except ValueError:
        pass
    return f"{fallback_dir}/{path.name}"


def _json_safe(value: Any) -> Any:
    """Convert NumPy scalar values recursively before serialising audit output."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(value), ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _read_json(path: Path, description: str) -> Any:
    if not path.is_file():
        raise InputValidationError(f"missing {description}: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InputValidationError(f"invalid {description}: {path}: {exc}") from exc


def _as_finite_number(value: Any, description: str) -> float:
    if isinstance(value, bool):
        raise InputValidationError(f"{description} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise InputValidationError(f"{description} must be a finite number") from exc
    if not math.isfinite(number):
        raise InputValidationError(f"{description} must be a finite number")
    return number


def _as_positive_int(value: Any, description: str) -> int:
    number = _as_finite_number(value, description)
    if number <= 0 or not number.is_integer():
        raise InputValidationError(f"{description} must be a positive integer")
    return int(number)


def _require_string(value: Any, description: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InputValidationError(f"{description} must be a non-empty string")
    return value.strip()


def _normalise_image_key(value: Any, description: str) -> str:
    """Accept one image basename, never an arbitrary relative path."""
    key = _require_string(value, description).replace("\\", "/")
    path = PurePosixPath(key)
    if (
        path.is_absolute()
        or len(path.parts) != 1
        or path.name != key
        or path.name in {".", ".."}
    ):
        raise InputValidationError(f"{description} must be an image basename")
    return path.name


def _validate_expected_image_keys(
    value: Any, description: str, n_images: int
) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise InputValidationError(f"{description} must be a list of image basenames")
    keys = tuple(
        _normalise_image_key(key, f"{description}[{index}]")
        for index, key in enumerate(value)
    )
    if len(keys) != n_images:
        raise InputValidationError(
            f"{description} image parity failed: expected {n_images} keys, found {len(keys)}"
        )
    if len(set(keys)) != len(keys):
        raise InputValidationError(f"{description} contains duplicate image keys")
    return keys


def _sidecar_image_inventories(
    manifest_path: Path, locations: Sequence[Mapping[str, Any]]
) -> dict[str, tuple[str, ...]]:
    """Read canonical collection image identities from a release manifest."""
    path = manifest_path.parent / "dataset_manifest.json"
    raw = _read_json(path, "sibling dataset manifest")
    files = raw.get("files") if isinstance(raw, Mapping) else None
    if not isinstance(files, Mapping):
        raise InputValidationError(f"dataset manifest files must be an object: {path}")

    inventories: dict[str, tuple[str, ...]] = {}
    for location in locations:
        folder = str(location["folder"])
        keys: list[str] = []
        for raw_path in files:
            if not isinstance(raw_path, str):
                raise InputValidationError(f"dataset manifest has a non-string path: {path}")
            candidate = PurePosixPath(raw_path.replace("\\", "/"))
            if (
                len(candidate.parts) == 2
                and candidate.parts[0] == folder
                and candidate.suffix.lower() in IMAGE_SUFFIXES
            ):
                keys.append(_normalise_image_key(candidate.name, f"{path}:{raw_path}"))
        inventories[folder] = _validate_expected_image_keys(
            keys, f"dataset manifest inventory for {folder}", int(location["n_images"])
        )
    return inventories


def _validate_manifest(manifest_path: Path) -> dict[str, Any]:
    raw = _read_json(manifest_path, "manifest")
    if not isinstance(raw, Mapping):
        raise InputValidationError("manifest must be a JSON object")
    declared_inventories = raw.get("expected_image_keys", {})
    if not isinstance(declared_inventories, Mapping):
        raise InputValidationError("manifest expected_image_keys must be an object")

    models = raw.get("models")
    if not isinstance(models, Mapping) or set(models) != set(DETECTORS):
        raise InputValidationError(
            "manifest models must contain exactly: " + ", ".join(DETECTORS)
        )
    validated_models: dict[str, dict[str, Any]] = {}
    for detector in DETECTORS:
        model = models[detector]
        if not isinstance(model, Mapping):
            raise InputValidationError(f"manifest models.{detector} must be an object")
        validated_models[detector] = {
            "name": _require_string(model.get("name"), f"models.{detector}.name")
        }
        # Preserve optional metadata such as checkpoint provenance for downstream use.
        for key, value in model.items():
            if key != "name":
                validated_models[detector][str(key)] = value

    villages = raw.get("villages")
    if not isinstance(villages, list) or len(villages) != 13:
        raise InputValidationError("manifest villages must contain exactly 13 villages")
    validated_villages: list[dict[str, Any]] = []
    seen_folders: set[str] = set()
    for index, village in enumerate(villages):
        if not isinstance(village, Mapping):
            raise InputValidationError(f"villages[{index}] must be an object")
        folder = _require_string(village.get("folder"), f"villages[{index}].folder")
        if folder in seen_folders:
            raise InputValidationError(f"duplicate village folder in manifest: {folder}")
        seen_folders.add(folder)
        local_inventory = village.get("expected_image_keys")
        shared_inventory = declared_inventories.get(folder)
        if local_inventory is not None and shared_inventory is not None:
            raise InputValidationError(
                f"villages[{index}] must not duplicate expected_image_keys declared at manifest level"
            )
        validated_villages.append(
            {
                "folder": folder,
                "name": _require_string(village.get("name"), f"villages[{index}].name"),
                "region": _require_string(
                    village.get("region"), f"villages[{index}].region"
                ),
                "n_buildings": _as_positive_int(
                    village.get("n_buildings"), f"villages[{index}].n_buildings"
                ),
                "n_images": _as_positive_int(
                    village.get("n_images"), f"villages[{index}].n_images"
                ),
                "expected_image_keys": (
                    local_inventory if local_inventory is not None else shared_inventory
                ),
            }
        )

    ruins = raw.get("ruins")
    if not isinstance(ruins, Mapping):
        raise InputValidationError("manifest ruins must be an object")
    ruins_folder = _require_string(ruins.get("folder"), "ruins.folder")
    local_ruins_inventory = ruins.get("expected_image_keys")
    shared_ruins_inventory = declared_inventories.get(ruins_folder)
    if local_ruins_inventory is not None and shared_ruins_inventory is not None:
        raise InputValidationError(
            "ruins must not duplicate expected_image_keys declared at manifest level"
        )
    validated_ruins = {
        "folder": ruins_folder,
        "name": _require_string(ruins.get("name"), "ruins.name"),
        "n_images": _as_positive_int(ruins.get("n_images"), "ruins.n_images"),
        "expected_image_keys": (
            local_ruins_inventory
            if local_ruins_inventory is not None
            else shared_ruins_inventory
        ),
    }
    if validated_ruins["folder"] in seen_folders:
        raise InputValidationError("ruins.folder must not duplicate a village folder")

    all_locations = [*validated_villages, validated_ruins]
    valid_folders = {str(location["folder"]) for location in all_locations}
    unknown_inventory_folders = sorted(
        str(folder) for folder in declared_inventories if folder not in valid_folders
    )
    if unknown_inventory_folders:
        raise InputValidationError(
            "manifest expected_image_keys has unknown folders: "
            + ", ".join(unknown_inventory_folders)
        )
    sidecar_inventories: dict[str, tuple[str, ...]] = {}
    if any(location["expected_image_keys"] is None for location in all_locations):
        sidecar_inventories = _sidecar_image_inventories(manifest_path, all_locations)
    for location in all_locations:
        configured = location["expected_image_keys"]
        if configured is not None:
            location["expected_image_keys"] = _validate_expected_image_keys(
                configured,
                f"expected image keys for {location['folder']}",
                int(location["n_images"]),
            )
            continue
        inventory = sidecar_inventories.get(str(location["folder"]))
        if inventory is None:
            raise InputValidationError(
                f"missing expected image keys for {location['folder']}; provide "
                "expected_image_keys or a sibling dataset_manifest.json"
            )
        location["expected_image_keys"] = _validate_expected_image_keys(
            list(inventory),
            f"expected image keys for {location['folder']}",
            int(location["n_images"]),
        )

    thresholds = raw.get("thresholds")
    required_thresholds = ("confidence", "iou", "L1", "L2", "L3")
    if not isinstance(thresholds, Mapping) or not set(required_thresholds).issubset(thresholds):
        raise InputValidationError(
            "manifest thresholds must contain confidence, iou, L1, L2, and L3"
        )
    validated_thresholds = {
        key: _as_finite_number(thresholds[key], f"thresholds.{key}")
        for key in required_thresholds
    }
    for key in ("confidence", "iou"):
        if not 0.0 <= validated_thresholds[key] <= 1.0:
            raise InputValidationError(f"thresholds.{key} must be in [0, 1]")
    for key in ("L1", "L2", "L3"):
        if validated_thresholds[key] < 0.0:
            raise InputValidationError(f"thresholds.{key} must be non-negative")

    paired_folder = ruins.get("comparison_village_folder")
    if paired_folder is not None:
        paired_folder = _require_string(paired_folder, "ruins.comparison_village_folder")
        if paired_folder not in seen_folders:
            raise InputValidationError(
                "ruins.comparison_village_folder must identify a manifest village"
            )
    else:
        matches = [
            village["folder"]
            for village in validated_villages
            if village["name"].casefold() == "hetu ala"
        ]
        if len(matches) != 1:
            raise InputValidationError(
                "manifest needs exactly one village named 'Hetu Ala' or "
                "ruins.comparison_village_folder"
            )
        paired_folder = matches[0]

    return {
        "models": validated_models,
        "villages": validated_villages,
        "ruins": validated_ruins,
        "thresholds": validated_thresholds,
        "comparison_village_folder": paired_folder,
        "known_historical_leakage": raw.get("known_historical_leakage"),
    }


def _validate_detection(record: Any, description: str) -> tuple[int, float]:
    if not isinstance(record, (list, tuple)) or len(record) != 6:
        raise InputValidationError(
            f"{description} must be a [class_id, score, x1, y1, x2, y2] list"
        )
    class_number = _as_finite_number(record[0], f"{description}.class_id")
    if not class_number.is_integer() or int(class_number) not in CLASS_ID_TO_FEATURE:
        raise InputValidationError(f"{description} has an unsupported class_id")
    score = _as_finite_number(record[1], f"{description}.score")
    if not 0.0 <= score <= 1.0:
        raise InputValidationError(f"{description}.score must be in [0, 1]")
    x1, y1, x2, y2 = (
        _as_finite_number(record[index], f"{description}.coordinate[{index - 2}]")
        for index in range(2, 6)
    )
    if x2 < x1 or y2 < y1:
        raise InputValidationError(f"{description} has an inverted bounding box")
    return int(class_number), score


def _load_bbox_counts(
    bbox_dir: Path,
    detector: str,
    location: Mapping[str, Any],
    confidence_threshold: float,
    *, require_provenance: bool = False,
) -> dict[str, Any]:
    path = bbox_dir / f"{detector}__{location['folder']}.json"
    raw = _read_json(path, f"bbox artifact for {detector}/{location['folder']}")
    provenance_weights = None
    if require_provenance:
        sidecar = path.with_suffix('.meta.json')
        meta = _read_json(sidecar, f"bbox provenance for {detector}/{location['folder']}")
        if meta.get('model') != detector or meta.get('predictions_sha256') != hashlib.sha256(path.read_bytes()).hexdigest():
            raise InputValidationError(f"bbox prediction provenance failed for {detector}/{location['folder']}")
        if not isinstance(meta.get('weights_sha256'), str) or len(meta['weights_sha256']) != 64:
            raise InputValidationError(f"bbox checkpoint provenance missing for {detector}/{location['folder']}")
        provenance_weights = meta['weights_sha256']
    if not isinstance(raw, Mapping):
        raise InputValidationError(f"bbox artifact must be an image-to-detections object: {path}")
    expected_image_keys = set(location["expected_image_keys"])
    if len(expected_image_keys) != location["n_images"]:
        raise InputValidationError(
            f"expected image inventory parity failed for {location['folder']}: "
            f"expected {location['n_images']} image keys, found {len(expected_image_keys)}"
        )
    unexpected_image_keys = sorted(set(raw) - expected_image_keys)
    if unexpected_image_keys:
        raise InputValidationError(
            f"bbox artifact has unexpected image key(s) for {detector}/{location['folder']}: "
            + ", ".join(unexpected_image_keys)
        )
    missing_image_keys = sorted(expected_image_keys - set(raw))
    if missing_image_keys:
        raise InputValidationError(
            f"bbox artifact has missing image key(s) for {detector}/{location['folder']}: "
            + ", ".join(missing_image_keys)
        )

    counts = {feature: 0 for feature in FEATURES}
    presence = {feature: 0 for feature in FEATURES}
    for image_name, detections in raw.items():
        if not isinstance(image_name, str) or not image_name.strip():
            raise InputValidationError(f"bbox artifact has an invalid image key: {path}")
        if not isinstance(detections, list):
            raise InputValidationError(f"bbox detections for {image_name} must be a list: {path}")
        image_features: set[str] = set()
        for detection_index, detection in enumerate(detections):
            class_id, score = _validate_detection(
                detection, f"{path.name}:{image_name}[{detection_index}]"
            )
            if score >= confidence_threshold:
                feature = CLASS_ID_TO_FEATURE[class_id]
                counts[feature] += 1
                image_features.add(feature)
        for feature in image_features:
            presence[feature] += 1

    n_images = location["n_images"]
    return {
        "folder": location["folder"],
        "name": location["name"],
        "n_images": n_images,
        "bbox_image_key_count": len(raw),
        "unrepresented_expected_images": n_images - len(raw),
        "detections": counts,
        "detections_per_image": {
            feature: counts[feature] / n_images for feature in FEATURES
        },
        "images_with_one_or_more": presence,
        "presence_rate_pct": {
            feature: 100.0 * presence[feature] / n_images for feature in FEATURES
        },
        "source_path": f"bbox/{path.name}",
        "source_weights_sha256": provenance_weights,
    }


def _validate_bbox_directory(bbox_dir: Path, manifest: Mapping[str, Any]) -> None:
    if not bbox_dir.is_dir():
        raise InputValidationError(f"missing bbox directory: {bbox_dir}")
    expected_folders = [village["folder"] for village in manifest["villages"]]
    expected_folders.append(manifest["ruins"]["folder"])
    for detector in DETECTORS:
        expected_names = {f"{detector}__{folder}.json" for folder in expected_folders}
        actual_names = {path.name for path in bbox_dir.glob(f"{detector}__*.json")
                        if not path.name.endswith('.meta.json')}
        missing = sorted(expected_names - actual_names)
        unexpected = sorted(actual_names - expected_names)
        if missing:
            raise InputValidationError(
                f"missing bbox artifacts for {detector}: {', '.join(missing)}"
            )
        if unexpected:
            raise InputValidationError(
                f"unexpected bbox artifacts for {detector}: {', '.join(unexpected)}"
            )


def _find_f1_path(f1_dir: Path, detector: str) -> Path:
    candidates = [
        f1_dir / detector / "per_class_f1.json",
        f1_dir / LEGACY_F1_DIRECTORIES[detector] / "per_class_f1.json",
    ]
    existing = [candidate for candidate in candidates if candidate.is_file()]
    if not existing:
        raise InputValidationError(f"missing own F1 artifact for {detector} under {f1_dir}")
    if len(existing) > 1:
        raise InputValidationError(
            f"ambiguous own F1 artifacts for {detector}; keep one canonical source under {f1_dir}"
        )
    return existing[0]


def _load_own_f1(
    f1_dir: Path, detector: str, model_name: str, thresholds: Mapping[str, float],
    *, require_provenance: bool = False
) -> tuple[dict[str, float], Path]:
    path = _find_f1_path(f1_dir, detector)
    raw = _read_json(path, f"own F1 artifact for {detector}")
    if not isinstance(raw, Mapping):
        raise InputValidationError(f"F1 artifact must be an object: {path}")
    if raw.get("detector") != detector:
        raise InputValidationError(f"F1 detector parity failed for {detector}: {path}")
    recorded_name = raw.get("detector_name")
    if recorded_name is not None and recorded_name != model_name:
        raise InputValidationError(f"F1 detector name parity failed for {detector}: {path}")
    confidence = _as_finite_number(raw.get("conf_thresh"), f"{path}.conf_thresh")
    iou = _as_finite_number(raw.get("iou_thresh"), f"{path}.iou_thresh")
    if not math.isclose(confidence, thresholds["confidence"], abs_tol=1e-12):
        raise InputValidationError(f"F1 confidence threshold parity failed for {detector}: {path}")
    if not math.isclose(iou, thresholds["iou"], abs_tol=1e-12):
        raise InputValidationError(f"F1 IoU threshold parity failed for {detector}: {path}")
    per_class = raw.get("per_class")
    if not isinstance(per_class, Mapping):
        raise InputValidationError(f"F1 per_class is missing for {detector}: {path}")
    f1: dict[str, float] = {}
    for feature in FEATURES:
        metrics = per_class.get(feature)
        if not isinstance(metrics, Mapping):
            raise InputValidationError(f"F1 label parity failed for {detector}: missing {feature}")
        value = _as_finite_number(metrics.get("F1"), f"{path}:{feature}.F1")
        if not 0.0 < value <= 1.0:
            raise InputValidationError(
                f"own F1 must be a positive finite F1 in (0, 1] for {detector}/{feature}"
            )
        f1[feature] = value
    if require_provenance:
        meta_path = path.parent / "predictions.meta.json"
        if not meta_path.is_file():
            raise InputValidationError(f"missing predictions metadata for {detector}: {meta_path}")
        meta = _read_json(meta_path, f"prediction metadata for {detector}")
        predictions_path = path.parent / "predictions.json"
        if not predictions_path.is_file() or meta.get("predictions_sha256") != hashlib.sha256(predictions_path.read_bytes()).hexdigest():
            raise InputValidationError(f"prediction metadata hash failed for {detector}: {predictions_path}")
        if raw.get("source_predictions_sha256") != meta.get("predictions_sha256"):
            raise InputValidationError(f"F1 predictions provenance failed for {detector}: {path}")
        if raw.get("source_weights_sha256") != meta.get("weights_sha256"):
            raise InputValidationError(f"F1 checkpoint provenance failed for {detector}: {path}")
        if raw.get("source_split_sha256") != meta.get("split_sha256"):
            raise InputValidationError(f"F1 split provenance failed for {detector}: {path}")
    return f1, path


def _min_max(values: np.ndarray) -> np.ndarray:
    if not np.isfinite(values).all():
        raise InputValidationError("non-finite per-building rate")
    lower = float(np.min(values))
    upper = float(np.max(values))
    if upper == lower:
        return np.zeros_like(values, dtype=float)
    return (values - lower) / (upper - lower)


def _entropy_weights(rates: Mapping[str, np.ndarray]) -> tuple[dict[str, float], dict[str, float]]:
    if all(float(np.ptp(rates[feature])) == 0.0 for feature in FEATURES):
        raise InputValidationError(
            "all feature rates are constant; EWM cannot derive objective weights"
        )
    n_villages = len(rates[FEATURES[0]])
    if n_villages < 2:
        raise InputValidationError("EWM requires at least two villages")
    entropy_factor = 1.0 / math.log(n_villages)
    information: dict[str, float] = {}
    for feature in FEATURES:
        scaled = _min_max(rates[feature]) + EPSILON
        proportions = scaled / float(np.sum(scaled))
        entropy = -entropy_factor * float(np.sum(proportions * np.log(proportions)))
        info = 1.0 - entropy
        # Round-off can create a tiny negative zero-information value.
        information[feature] = 0.0 if abs(info) < 1e-12 else info
    total = float(sum(information.values()))
    if not math.isfinite(total) or total <= 0.0:
        raise InputValidationError("EWM information total is non-positive")
    weights = {feature: information[feature] / total for feature in FEATURES}
    if not all(math.isfinite(weight) and weight >= 0.0 for weight in weights.values()):
        raise InputValidationError("EWM produced invalid weights")
    return weights, information


def _build_schemes(ewm_weights: Mapping[str, float], f1: Mapping[str, float]) -> dict[str, dict[str, float]]:
    f1_total = float(sum(f1.values()))
    if not math.isfinite(f1_total) or f1_total <= 0.0:
        raise InputValidationError("own F1 total is non-positive")
    inverse = {feature: 1.0 / f1[feature] for feature in FEATURES}
    inverse_total = float(sum(inverse.values()))
    return {
        "S1_EWM": dict(ewm_weights),
        "S2_EQUAL": {feature: 1.0 / 3.0 for feature in FEATURES},
        "S3_F1_PROPORTIONAL": {feature: f1[feature] / f1_total for feature in FEATURES},
        "S4_F1_INVERSE": {feature: inverse[feature] / inverse_total for feature in FEATURES},
        "S5_CHIMNEY_DOMINANT": {"Roof": 0.15, "Chimney": 0.60, "Window": 0.25},
        "S6_CHIMNEY_REDUCED": {"Roof": 0.25, "Chimney": 0.35, "Window": 0.40},
    }


def _scores_and_ranks(
    rates: Mapping[str, np.ndarray], schemes: Mapping[str, Mapping[str, float]]
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    normalized = {feature: _min_max(rates[feature]) for feature in FEATURES}
    scores: dict[str, np.ndarray] = {}
    ranks: dict[str, np.ndarray] = {}
    for scheme in SCHEME_ORDER:
        weights = schemes[scheme]
        score = 100.0 * sum(weights[feature] * normalized[feature] for feature in FEATURES)
        if not np.isfinite(score).all():
            raise InputValidationError(f"non-finite MASI score for {scheme}")
        rank = rankdata(-score, method="min").astype(int)
        if not np.isfinite(rank).all() or len(set(rank.tolist())) == 1:
            raise InputValidationError(f"constant MASI ranking for {scheme}")
        scores[scheme] = score
        ranks[scheme] = rank
    return normalized, scores, ranks


def _kendall_matrix(ranks: Mapping[str, np.ndarray]) -> tuple[list[list[float]], list[float]]:
    matrix: list[list[float]] = []
    upper: list[float] = []
    for left_index, left_scheme in enumerate(SCHEME_ORDER):
        row: list[float] = []
        for right_index, right_scheme in enumerate(SCHEME_ORDER):
            if left_index == right_index:
                value = 1.0
            else:
                value = float(kendalltau(ranks[left_scheme], ranks[right_scheme]).statistic)
                if not math.isfinite(value):
                    raise InputValidationError("non-finite L1 Kendall tau")
            row.append(value)
            if right_index > left_index:
                upper.append(value)
        matrix.append(row)
    return matrix, upper


def _top_names(
    villages: Sequence[Mapping[str, Any]], scores: np.ndarray, count: int
) -> list[str]:
    order = sorted(range(len(villages)), key=lambda index: (-float(scores[index]), index))
    return [str(villages[index]["name"]) for index in order[:count]]


def _ordered_intersection(
    sequences: Iterable[Sequence[str]], manifest_order: Sequence[str]
) -> list[str]:
    sets = [set(sequence) for sequence in sequences]
    if not sets:
        return []
    intersection = set.intersection(*sets)
    return [name for name in manifest_order if name in intersection]


def _all_equal_sets(sequences: Iterable[Sequence[str]]) -> bool:
    values = [set(sequence) for sequence in sequences]
    return bool(values) and all(value == values[0] for value in values[1:])


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow(_json_safe(row))


def _write_detector_outputs(output_dir: Path, analysis: Mapping[str, Any]) -> None:
    detector_dir = output_dir / analysis["detector"]
    detector_dir.mkdir(parents=True, exist_ok=True)
    _write_json(detector_dir / f"village_counts_{analysis['detector']}.json", analysis["counts"])
    _write_csv(
        detector_dir / "ewm_weights.csv",
        ("feature", "ewm_weight", "information"),
        (
            {
                "feature": feature,
                "ewm_weight": analysis["ewm_weights"][feature],
                "information": analysis["ewm_information"][feature],
            }
            for feature in FEATURES
        ),
    )
    fields = [
        "folder",
        "village",
        "region",
        "n_buildings",
        "n_images",
    ]
    fields += [f"{feature}_count" for feature in FEATURES]
    fields += [f"{feature}_per_building" for feature in FEATURES]
    for scheme in SCHEME_ORDER:
        fields.extend((f"{scheme}_score", f"{scheme}_rank"))
    rows = []
    for index, village in enumerate(analysis["villages"]):
        row: dict[str, Any] = {
            "folder": village["folder"],
            "village": village["name"],
            "region": village["region"],
            "n_buildings": village["n_buildings"],
            "n_images": village["n_images"],
        }
        for feature in FEATURES:
            row[f"{feature}_count"] = village["detections"][feature]
            row[f"{feature}_per_building"] = analysis["rates"][feature][index]
        for scheme in SCHEME_ORDER:
            row[f"{scheme}_score"] = analysis["scores"][scheme][index]
            row[f"{scheme}_rank"] = analysis["ranks"][scheme][index]
        rows.append(row)
    _write_csv(detector_dir / "masi_table.csv", fields, rows)
    tau_rows = []
    for index, scheme in enumerate(SCHEME_ORDER):
        row = {"scheme": scheme, "label": SCHEME_LABELS[scheme]}
        row.update(
            {other: analysis["l1_tau_matrix"][index][other_index] for other_index, other in enumerate(SCHEME_ORDER)}
        )
        tau_rows.append(row)
    _write_csv(
        detector_dir / "l1_kendall_tau.csv",
        ("scheme", "label", *SCHEME_ORDER),
        tau_rows,
    )


def _analyse_detector(
    bbox_dir: Path, f1_dir: Path, manifest: Mapping[str, Any], detector: str,
    *, require_provenance: bool = False
) -> dict[str, Any]:
    thresholds = manifest["thresholds"]
    village_records: list[dict[str, Any]] = []
    for village in manifest["villages"]:
        counts = _load_bbox_counts(bbox_dir, detector, village, thresholds["confidence"], require_provenance=require_provenance)
        record = {**village, **counts}
        village_records.append(record)
    ruins = _load_bbox_counts(bbox_dir, detector, manifest["ruins"], thresholds["confidence"], require_provenance=require_provenance)
    f1, f1_path = _load_own_f1(
        f1_dir, detector, manifest["models"][detector]["name"], thresholds,
        require_provenance=require_provenance
    )
    if require_provenance:
        expected_weights = f1_path.parent.joinpath("predictions.meta.json")
        f1_meta = _read_json(expected_weights, f"prediction metadata for {detector}")
        weights = {record.get("source_weights_sha256") for record in [*village_records, ruins]}
        if weights != {f1_meta.get("weights_sha256")}:
            raise InputValidationError(f"bbox/F1 checkpoint provenance mismatch for {detector}")
    rates = {
        feature: np.asarray(
            [record["detections"][feature] / record["n_buildings"] for record in village_records],
            dtype=float,
        )
        for feature in FEATURES
    }
    ewm_weights, ewm_information = _entropy_weights(rates)
    schemes = _build_schemes(ewm_weights, f1)
    normalized, scores, ranks = _scores_and_ranks(rates, schemes)
    tau_matrix, tau_upper = _kendall_matrix(ranks)
    counts_payload = {
        "detector": detector,
        "detector_name": manifest["models"][detector]["name"],
        "confidence_threshold": thresholds["confidence"],
        "source_f1_path": f"f1/{detector}/per_class_f1.json",
        "villages": village_records,
        "ruins": ruins,
    }
    return {
        "detector": detector,
        "detector_name": manifest["models"][detector]["name"],
        "villages": village_records,
        "ruins": ruins,
        "counts": counts_payload,
        "f1": f1,
        "rates": {feature: rates[feature].tolist() for feature in FEATURES},
        "normalized_rates": {feature: normalized[feature].tolist() for feature in FEATURES},
        "ewm_weights": ewm_weights,
        "ewm_information": ewm_information,
        "schemes": {
            scheme: {"label": SCHEME_LABELS[scheme], "weights": schemes[scheme]}
            for scheme in SCHEME_ORDER
        },
        "scores": {scheme: scores[scheme].tolist() for scheme in SCHEME_ORDER},
        "ranks": {scheme: ranks[scheme].tolist() for scheme in SCHEME_ORDER},
        "l1_tau_matrix": tau_matrix,
        "l1_upper_triangle": tau_upper,
        "l1_minimum_kendall_tau": min(tau_upper),
        "l1_mean_kendall_tau": float(np.mean(tau_upper)),
        "l1_maximum_kendall_tau": max(tau_upper),
    }


def _pairwise_s1(analyses: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for left, right in combinations(DETECTORS, 2):
        left_rank = np.asarray(analyses[left]["ranks"]["S1_EWM"], dtype=float)
        right_rank = np.asarray(analyses[right]["ranks"]["S1_EWM"], dtype=float)
        rho = spearmanr(left_rank, right_rank)
        tau = kendalltau(left_rank, right_rank)
        if not math.isfinite(float(rho.statistic)) or not math.isfinite(float(tau.statistic)):
            raise InputValidationError("non-finite cross-detector S1 correlation")
        rows.append(
            {
                "detector_a": left,
                "detector_b": right,
                "spearman_rho": float(rho.statistic),
                "spearman_pvalue": float(rho.pvalue),
                "kendall_tau": float(tau.statistic),
                "kendall_pvalue": float(tau.pvalue),
            }
        )
    return rows


def _top_overlap(
    analyses: Mapping[str, Mapping[str, Any]], villages: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    manifest_order = [str(village["name"]) for village in villages]

    def collect(rankings: Mapping[str, np.ndarray], count: int) -> dict[str, Any]:
        by_ranking = {
            key: _top_names(villages, score, count) for key, score in rankings.items()
        }
        sequences = list(by_ranking.values())
        return {
            "top_n": count,
            "rankings": by_ranking,
            "intersection": _ordered_intersection(sequences, manifest_order),
            "union": [
                name for name in manifest_order if any(name in sequence for sequence in sequences)
            ],
            "all_equal": _all_equal_sets(sequences),
        }

    s1_rankings = {
        detector: np.asarray(analyses[detector]["scores"]["S1_EWM"], dtype=float)
        for detector in DETECTORS
    }
    all_18_rankings = {
        f"{detector}/{scheme}": np.asarray(analyses[detector]["scores"][scheme], dtype=float)
        for detector in DETECTORS
        for scheme in SCHEME_ORDER
    }
    return {
        "s1": {"top_3": collect(s1_rankings, 3), "top_5": collect(s1_rankings, 5)},
        "all_18": {
            "top_3": collect(all_18_rankings, 3),
            "top_5": collect(all_18_rankings, 5),
        },
    }


def _hetu_ala_statistics(
    analyses: Mapping[str, Mapping[str, Any]], paired_folder: str
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for detector in DETECTORS:
        analysis = analyses[detector]
        paired = next(
            village for village in analysis["villages"] if village["folder"] == paired_folder
        )
        ruins = analysis["ruins"]
        ruins_density = ruins["detections_per_image"]["Chimney"]
        village_density = paired["detections_per_image"]["Chimney"]
        ruins_presence = ruins["presence_rate_pct"]["Chimney"]
        village_presence = paired["presence_rate_pct"]["Chimney"]
        results[detector] = {
            "detector_name": analysis["detector_name"],
            "measure_note": (
                "detections_per_image is the historical paper implementation; "
                "presence_rate_pct is reported separately and is not substituted for it."
            ),
            "ruins": {
                "folder": ruins["folder"],
                "n_images": ruins["n_images"],
                "chimney_detection_count": ruins["detections"]["Chimney"],
                "detections_per_image": ruins_density,
                "images_with_one_or_more_chimneys": ruins["images_with_one_or_more"]["Chimney"],
                "presence_rate_pct": ruins_presence,
            },
            "village": {
                "folder": paired["folder"],
                "name": paired["name"],
                "n_images": paired["n_images"],
                "chimney_detection_count": paired["detections"]["Chimney"],
                "detections_per_image": village_density,
                "images_with_one_or_more_chimneys": paired["images_with_one_or_more"]["Chimney"],
                "presence_rate_pct": village_presence,
            },
            "detection_density_ratio": (
                ruins_density / village_density if village_density > 0.0 else None
            ),
            "presence_rate_ratio": (
                ruins_presence / village_presence if village_presence > 0.0 else None
            ),
        }
    return results


def _hetu_ala_table14(
    analyses: Mapping[str, Mapping[str, Any]], paired_folder: str
) -> dict[str, Any]:
    """Calculate the paper's S1 MASI, sample-z-score, and rank summary."""
    results: dict[str, Any] = {}
    for detector in DETECTORS:
        analysis = analyses[detector]
        indices = [
            index
            for index, village in enumerate(analysis["villages"])
            if village["folder"] == paired_folder
        ]
        if len(indices) != 1:
            raise InputValidationError("Hetu Ala comparison village is not uniquely defined")
        index = indices[0]
        scores = np.asarray(analysis["scores"]["S1_EWM"], dtype=float)
        mean = float(np.mean(scores))
        sample_std = float(np.std(scores, ddof=1))
        if not math.isfinite(sample_std) or sample_std <= 0.0:
            raise InputValidationError("Hetu Ala z-score requires non-constant S1 scores")
        village = analysis["villages"][index]
        results[detector] = {
            "detector": detector,
            "detector_name": analysis["detector_name"],
            "folder": village["folder"],
            "village": village["name"],
            "s1_masi": float(scores[index]),
            "s1_rank": int(analysis["ranks"]["S1_EWM"][index]),
            "s1_mean_masi": mean,
            "s1_sample_std": sample_std,
            "s1_z_score": float((scores[index] - mean) / sample_std),
        }
    return results


def _known_leakage_notice(manifest_value: Any) -> dict[str, Any]:
    if isinstance(manifest_value, Mapping):
        return dict(manifest_value)
    return {
        "status": "not_supplied",
        "note": (
            "This manifest does not provide a split-independence assessment. "
            "The statistics stage reproduces saved artifacts and does not independently "
            "validate dataset provenance or split independence."
        ),
    }


def _build_comparison(
    analyses: Mapping[str, Mapping[str, Any]], manifest: Mapping[str, Any]
) -> dict[str, Any]:
    weights_by_feature = {
        feature: {detector: analyses[detector]["ewm_weights"][feature] for detector in DETECTORS}
        for feature in FEATURES
    }
    spreads = {
        feature: max(weights.values()) - min(weights.values())
        for feature, weights in weights_by_feature.items()
    }
    pairwise = _pairwise_s1(analyses)
    l1_per_detector = {
        detector: {
            "minimum_kendall_tau": analyses[detector]["l1_minimum_kendall_tau"],
            "mean_kendall_tau": analyses[detector]["l1_mean_kendall_tau"],
            "maximum_kendall_tau": analyses[detector]["l1_maximum_kendall_tau"],
        }
        for detector in DETECTORS
    }
    l1_value = min(item["minimum_kendall_tau"] for item in l1_per_detector.values())
    l2_value = max(spreads.values())
    l3_value = min(row["spearman_rho"] for row in pairwise)
    thresholds = manifest["thresholds"]
    l1 = {
        "threshold": thresholds["L1"],
        "value": l1_value,
        "per_detector": l1_per_detector,
        "passed": l1_value >= thresholds["L1"],
    }
    l2 = {
        "threshold": thresholds["L2"],
        "per_feature_spread": spreads,
        "max_weight_spread": l2_value,
        "passed": l2_value <= thresholds["L2"],
    }
    l3 = {
        "threshold": thresholds["L3"],
        "pairwise_s1": pairwise,
        "minimum_spearman_rho": l3_value,
        "passed": l3_value >= thresholds["L3"],
    }
    table14 = _hetu_ala_table14(analyses, manifest["comparison_village_folder"])
    return {
        "weights_by_feature": weights_by_feature,
        "l1": l1,
        "l2": l2,
        "l3": l3,
        "top_overlap": _top_overlap(analyses, manifest["villages"]),
        "hetu_ala_stats": _hetu_ala_statistics(
            analyses, manifest["comparison_village_folder"]
        ),
        "hetu_ala_table14": table14,
    }


def _lookup_path(value: Any, path: Sequence[str]) -> Any:
    current = value
    for part in path:
        if not isinstance(current, Mapping) or part not in current:
            raise KeyError(".".join(path))
        current = current[part]
    return current


def _numeric_leaves(value: Any, prefix: tuple[str, ...] = ()) -> Iterable[tuple[tuple[str, ...], float]]:
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float, np.number)):
        yield prefix, _as_finite_number(value, ".".join(prefix) or "reference value")
        return
    if isinstance(value, Mapping):
        for key, child in value.items():
            yield from _numeric_leaves(child, (*prefix, str(key)))
        return
    raise InputValidationError(
        "reference expected values must be numeric leaves nested in JSON objects"
    )


def _compare_reference(reference_path: Path, result: Mapping[str, Any]) -> dict[str, Any]:
    raw = _read_json(reference_path, "reference output")
    if not isinstance(raw, Mapping):
        raise InputValidationError("reference output must be a JSON object")
    tolerance = _as_finite_number(raw.get("tolerance", 1e-6), "reference tolerance")
    if tolerance < 0.0:
        raise InputValidationError("reference tolerance must be non-negative")
    expected = raw.get("expected", raw)
    if not isinstance(expected, Mapping):
        raise InputValidationError("reference expected must be a JSON object")
    per_path_tolerances = raw.get("tolerances", {})
    if not isinstance(per_path_tolerances, Mapping):
        raise InputValidationError("reference tolerances must be an object")
    mismatches: list[dict[str, Any]] = []
    checked = 0
    for path, expected_value in _numeric_leaves(expected):
        checked += 1
        dotted = ".".join(path)
        path_tolerance = _as_finite_number(
            per_path_tolerances.get(dotted, tolerance), f"reference tolerance for {dotted}"
        )
        if path_tolerance < 0.0:
            raise InputValidationError(f"reference tolerance for {dotted} must be non-negative")
        try:
            actual_value = _lookup_path(result, path)
            actual_number = _as_finite_number(actual_value, f"computed value for {dotted}")
        except (KeyError, InputValidationError) as exc:
            mismatches.append(
                {
                    "path": dotted,
                    "expected": expected_value,
                    "actual": None,
                    "tolerance": path_tolerance,
                    "reason": str(exc),
                }
            )
            continue
        difference = abs(actual_number - expected_value)
        if difference > path_tolerance:
            mismatches.append(
                {
                    "path": dotted,
                    "expected": expected_value,
                    "actual": actual_number,
                    "absolute_difference": difference,
                    "tolerance": path_tolerance,
                }
            )
    return {
        "reference_path": _archive_relative(reference_path, "reference"),
        "default_tolerance": tolerance,
        "checked_numeric_values": checked,
        "passed": not mismatches,
        "mismatches": mismatches,
    }


def _write_comparison_outputs(output_dir: Path, comparison: Mapping[str, Any]) -> None:
    comparison_dir = output_dir / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(
        comparison_dir / "all_ewm_weights.csv",
        ("feature", *DETECTORS, "spread"),
        (
            {
                "feature": feature,
                **comparison["weights_by_feature"][feature],
                "spread": comparison["l2"]["per_feature_spread"][feature],
            }
            for feature in FEATURES
        ),
    )
    _write_json(comparison_dir / "l2_weight_spreads.json", comparison["l2"])
    _write_csv(
        comparison_dir / "pairwise_s1.csv",
        (
            "detector_a",
            "detector_b",
            "spearman_rho",
            "spearman_pvalue",
            "kendall_tau",
            "kendall_pvalue",
        ),
        comparison["l3"]["pairwise_s1"],
    )
    _write_json(comparison_dir / "top_overlap.json", comparison["top_overlap"])
    _write_json(comparison_dir / "hetu_ala_stats.json", comparison["hetu_ala_stats"])
    _write_csv(
        comparison_dir / "hetu_ala_table14.csv",
        (
            "detector",
            "detector_name",
            "folder",
            "village",
            "s1_masi",
            "s1_rank",
            "s1_mean_masi",
            "s1_sample_std",
            "s1_z_score",
        ),
        (comparison["hetu_ala_table14"][detector] for detector in DETECTORS),
    )


def run_analysis(
    *,
    bbox_dir: str | Path,
    f1_dir: str | Path,
    manifest_path: str | Path,
    output_dir: str | Path,
    reference_path: str | Path | None = None,
    require_provenance: bool = False,
) -> dict[str, Any]:
    """Run the deterministic statistics stage and write auditable artifacts.

    ``bbox_dir`` must contain exactly the 42 legacy files named
    ``{detector}__{village_folder}.json``.  ``f1_dir`` accepts either canonical
    detector folders (``frcn/`` etc.) or the historical ``*_MASI`` folders.
    No detector's F1 can silently substitute for another detector's F1.
    """
    bbox_path = Path(bbox_dir).expanduser().resolve()
    f1_path = Path(f1_dir).expanduser().resolve()
    manifest_file = Path(manifest_path).expanduser().resolve()
    output_path = Path(output_dir).expanduser().resolve()
    if not f1_path.is_dir():
        raise InputValidationError(f"missing F1 directory: {f1_path}")
    manifest = _validate_manifest(manifest_file)
    _validate_bbox_directory(bbox_path, manifest)
    analyses = {
        detector: _analyse_detector(bbox_path, f1_path, manifest, detector,
                                    require_provenance=require_provenance)
        for detector in DETECTORS
    }
    comparison = _build_comparison(analyses, manifest)
    certification = {
        "statistical_certification": {
            "L1": comparison["l1"],
            "L2": comparison["l2"],
            "L3": comparison["l3"],
            "all_layers_pass": (
                comparison["l1"]["passed"]
                and comparison["l2"]["passed"]
                and comparison["l3"]["passed"]
            ),
        },
        "scientific_validity": {
            "status": "not_independently_validated",
            "independence_claim_supported": False,
            "known_historical_leakage": _known_leakage_notice(
                manifest["known_historical_leakage"]
            ),
            "statement": (
                "Passing L1/L2/L3 reproduces computational robustness checks only. "
                "It must not be interpreted as evidence that the historical train, "
                "validation, and test partitions are independent."
            ),
        },
    }
    result: dict[str, Any] = {
        "manifest_path": "metadata/paper_v837.json",
        "detectors": analyses,
        "comparison": comparison,
        "certification": certification,
    }
    if reference_path is not None:
        result["reference_comparison"] = _compare_reference(
            Path(reference_path).expanduser().resolve(), result
        )

    output_path.mkdir(parents=True, exist_ok=True)
    for analysis in analyses.values():
        _write_detector_outputs(output_path, analysis)
    _write_comparison_outputs(output_path, comparison)
    _write_json(output_path / "certification.json", certification)
    if "reference_comparison" in result:
        _write_json(output_path / "reference_comparison.json", result["reference_comparison"])
    _write_json(output_path / "results.json", result)
    return _json_safe(result)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reproduce DACI EWM, L1/L2/L3, and Hetu Ala statistics from saved artifacts."
    )
    parser.add_argument("--bbox-dir", required=True, type=Path, help="Directory containing 42 bbox JSON artifacts")
    parser.add_argument("--f1-dir", required=True, type=Path, help="Directory containing per-detector per_class_f1.json files")
    parser.add_argument("--manifest", required=True, type=Path, help="Paper metadata manifest JSON")
    parser.add_argument("--output", required=True, type=Path, help="Directory for auditable CPU-analysis outputs")
    parser.add_argument("--reference", type=Path, help="Optional expected numeric-output JSON for tolerance comparison")
    parser.add_argument("--require-provenance", action="store_true",
                        help="Require F1 and bbox artifacts to be bound to predictions and checkpoint hashes")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run_analysis(
            bbox_dir=args.bbox_dir,
            f1_dir=args.f1_dir,
            manifest_path=args.manifest,
            output_dir=args.output,
            reference_path=args.reference,
            require_provenance=args.require_provenance,
        )
    except InputValidationError as exc:
        print(f"statistics input error: {exc}", file=sys.stderr)
        return 2
    statistical = result["certification"]["statistical_certification"]
    print(
        "statistics complete: "
        f"L1={statistical['L1']['value']:.6f}, "
        f"L2={statistical['L2']['max_weight_spread']:.6f}, "
        f"L3={statistical['L3']['minimum_spearman_rho']:.6f}"
    )
    if "reference_comparison" in result:
        state = "passed" if result["reference_comparison"]["passed"] else "failed"
        print(f"reference comparison: {state}")
    reference_passed = result.get("reference_comparison", {}).get("passed", True)
    return 0 if statistical["all_layers_pass"] and reference_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
