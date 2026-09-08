"""Paper-compatible P/R/F1: continuous IoU and greedy same-class matching.

Coordinates are used exactly as stored in VOC XML, without a +1 correction.
Like the original manchu_per_class_eval.py, difficult objects are included.
"""

import math
from pathlib import Path
import xml.etree.ElementTree as ET


LABELS = ("detached chimney", "gable roof", "ornamental south-facing window")
CLASS_ID_TO_FEATURE = {0: "Chimney", 1: "Roof", 2: "Window"}


def compute_iou(box1, box2):
    x1, y1, x2, y2 = box1
    gx1, gy1, gx2, gy2 = box2
    inter = max(0., min(x2, gx2) - max(x1, gx1)) * max(0., min(y2, gy2) - max(y1, gy1))
    union = (x2 - x1) * (y2 - y1) + (gx2 - gx1) * (gy2 - gy1) - inter
    return inter / union if union > 0 else 0.


def validate_box(box):
    if len(box) != 4 or not all(math.isfinite(float(v)) for v in box):
        raise ValueError("A bounding box needs four finite coordinates")
    if box[2] < box[0] or box[3] < box[1]:
        raise ValueError("Bounding box maxima precede minima")


def read_labels(dataset):
    path = Path(dataset) / "labels.txt"
    labels = tuple(line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip())
    if labels != LABELS:
        raise ValueError("labels.txt must contain chimney, roof, window in the published class order: " + repr(LABELS))
    return labels


def dataset_file(dataset, relative):
    root = Path(dataset).resolve()
    relative = Path(relative.replace("\\", "/"))
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root):
        raise ValueError("Dataset paths must be relative and remain inside the dataset")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def split_records(dataset, split):
    if split not in ("val", "test"):
        raise ValueError("Evaluation split must be val or test")
    path = Path(dataset) / (split + "_list.txt")
    records = []
    seen = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 2:
            raise ValueError(f"{path}:{line_number}: expected image and annotation relative paths")
        image, annotation = (dataset_file(dataset, value) for value in fields)
        if image in seen:
            raise ValueError(f"Duplicate image in split: {image}")
        seen.add(image)
        records.append((image, annotation))
    if not records:
        raise ValueError(f"No images in split: {path}")
    return records


def read_voc_split(dataset, split):
    root = Path(dataset).resolve()
    labels = read_labels(root)
    records = split_records(root, split)
    ground_truth = {}
    for image, annotation in records:
        objects = []
        for obj in ET.parse(annotation).getroot().findall("object"):
            name = obj.findtext("name", "").strip()
            if name not in labels:
                raise ValueError(f"Unknown annotation class {name!r}: {annotation}")
            box = obj.find("bndbox")
            if box is None:
                raise ValueError(f"Missing bndbox in {annotation}")
            coordinates = [float(box.findtext(key)) for key in ("xmin", "ymin", "xmax", "ymax")]
            validate_box(coordinates)
            objects.append([labels.index(name), *coordinates])
        ground_truth[image.relative_to(root).as_posix()] = objects
    return [image for image, _ in records], ground_truth


def _prf1(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.
    recall = tp / (tp + fn) if tp + fn else 0.
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.
    return {"P": precision, "R": recall, "F1": f1, "TP": tp, "FP": fp, "FN": fn}


def evaluate_predictions(predictions, ground_truth, detector, conf_thresh=.5, iou_thresh=.5):
    if not 0 <= conf_thresh <= 1 or not 0 < iou_thresh <= 1:
        raise ValueError("Confidence must be in [0, 1] and IoU in (0, 1]")
    unexpected = set(predictions) - set(ground_truth)
    if unexpected:
        raise ValueError(f"Prediction image missing from evaluation split: {sorted(unexpected)}")
    counts = {cid: {"TP": 0, "FP": 0, "FN": 0} for cid in CLASS_ID_TO_FEATURE}
    for image, gts in ground_truth.items():
        preds = predictions.get(image, [])
        for gt in gts:
            if len(gt) != 5 or gt[0] not in counts:
                raise ValueError(f"Invalid ground truth class or row for {image}")
            validate_box(gt[1:])
        for pred in preds:
            if len(pred) != 6 or pred[0] not in counts:
                raise ValueError(f"Invalid prediction class or row for {image}")
            if not math.isfinite(pred[1]) or not 0 <= pred[1] <= 1:
                raise ValueError(f"Invalid prediction score for {image}")
            validate_box(pred[2:])
        matched = set()
        for pred in sorted(preds, key=lambda row: row[1], reverse=True):
            if pred[1] < conf_thresh:
                continue
            best_iou, best_index = 0., -1
            for index, gt in enumerate(gts):
                if gt[0] == pred[0] and index not in matched:
                    overlap = compute_iou(pred[2:], gt[1:])
                    if overlap > best_iou:
                        best_iou, best_index = overlap, index
            if best_iou >= iou_thresh:
                counts[pred[0]]["TP"] += 1
                matched.add(best_index)
            else:
                counts[pred[0]]["FP"] += 1
        for index, gt in enumerate(gts):
            if index not in matched:
                counts[gt[0]]["FN"] += 1
    per_class = {CLASS_ID_TO_FEATURE[cid]: _prf1(**{key.lower(): value for key, value in counts[cid].items()})
                 for cid in (1, 0, 2)}
    per_class["Overall (micro)"] = _prf1(*(sum(row[key] for row in counts.values()) for key in ("TP", "FP", "FN")))
    return {"detector": detector, "conf_thresh": conf_thresh, "iou_thresh": iou_thresh,
            "per_class": per_class}


def threshold_ablation(predictions, ground_truth, detector, thresholds=(.5, .6, .7), iou_thresh=.5):
    return {str(threshold): evaluate_predictions(predictions, ground_truth, detector, threshold, iou_thresh)
            for threshold in thresholds}
