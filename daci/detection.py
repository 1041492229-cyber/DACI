"""One-process, one-model PaddleDetection worker for reproducible predictions."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform

from .metrics import LABELS, read_labels, read_voc_split, split_records, threshold_ablation, validate_box


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def collection_images(dataset, manifest_path):
    """Select only declared collections, retaining manifest order and full coverage."""
    root = Path(dataset).resolve()
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8-sig"))
    locations = [*manifest["villages"], manifest["ruins"]]
    images, seen = [], set()
    for location in locations:
        relative = Path(location["folder"])
        folder = (root / relative).resolve()
        if relative.is_absolute() or not folder.is_relative_to(root) or folder == root:
            raise ValueError("Collection folders must be relative paths inside the dataset")
        if folder in seen:
            raise ValueError(f"Repeated collection folder: {folder}")
        seen.add(folder)
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing collection folder: {folder}")
        selected = sorted(path.resolve() for path in folder.rglob("*")
                          if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
        if len(selected) != location["n_images"] or not selected:
            raise ValueError(f"Collection image count for {folder}: expected {location['n_images']}, found {len(selected)}")
        images.extend(selected)
    if len(set(images)) != len(images):
        raise ValueError("Collection folders overlap in their image paths")
    return images


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_model_config(model, cfg):
    architecture = {"frcn": "FasterRCNN", "ppyoloe": "YOLOv3", "rtdetr": "DETR"}[model]
    if cfg.get("architecture") != architecture:
        raise ValueError(f"Model {model} requires architecture {architecture}, got {cfg.get('architecture')}")
    if cfg.get("num_classes") != 3:
        raise ValueError("The Manchu detector must have exactly three classes")


def batch_predictions(im_ids, bbox_nums, bboxes, imid2path, input_root):
    """Associate ragged model outputs using image IDs, preserving empty images."""
    if len(im_ids) != len(bbox_nums) or sum(bbox_nums) != len(bboxes):
        raise ValueError("Prediction count does not match image IDs, bbox_num, and bbox rows")
    result = {}
    offset = 0
    root = Path(input_root).resolve()
    for image_id, count in zip(im_ids, bbox_nums):
        if count < 0 or int(count) != count:
            raise ValueError("Invalid bounding box count")
        if image_id not in imid2path:
            raise ValueError(f"Unknown image ID in prediction batch: {image_id}")
        key = Path(imid2path[image_id]).resolve().relative_to(root).as_posix()
        if key in result:
            raise ValueError(f"Duplicate image ID in prediction batch: {image_id}")
        rows = []
        for box in bboxes[offset:offset + int(count)]:
            if len(box) != 6:
                raise ValueError("Expected bbox rows [class, score, xmin, ymin, xmax, ymax]")
            if box[0] == -1:
                continue  # Paddle's explicit no-detection sentinel.
            cid, score = int(box[0]), float(box[1])
            if box[0] != cid or cid not in (0, 1, 2):
                raise ValueError(f"Unexpected prediction class: {box[0]}")
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f"Invalid prediction score: {score}")
            coordinates = [float(value) for value in box[2:]]
            validate_box(coordinates)
            rows.append([cid, score, *coordinates])
        result[key] = rows
        offset += int(count)
    return result


def config_files(config):
    import yaml

    files, active = {}, set()

    def visit(path):
        path = Path(path).resolve()
        if path in active:
            raise ValueError(f"Cyclic _BASE_ config inheritance: {path}")
        if path in files:
            return
        if not path.is_file():
            raise FileNotFoundError(path)
        active.add(path)
        # BaseLoader reads Paddle's custom YAML tags without constructing models.
        value = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
        for base in value.get("_BASE_", []):
            visit(path.parent / base)
        active.remove(path)
        files[path] = sha256(path)

    visit(config)
    return files


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def run(args):
    config, weights, dataset = (Path(value).resolve() for value in (args.config, args.weights, args.dataset))
    if not weights.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights}")
    if weights.suffix != ".pdparams":
        raise ValueError("--weights must point to an existing .pdparams checkpoint")
    closure = config_files(config)
    read_labels(dataset)
    labels_json = dataset / "infer_labels.json"
    categories = json.loads(labels_json.read_text(encoding="utf-8-sig")).get("categories", [])
    expected = {index: name for index, name in enumerate(LABELS)}
    if len(categories) != 3 or {row["id"]: row["name"] for row in categories} != expected:
        raise ValueError("infer_labels.json categories must match labels.txt IDs 0, 1, 2")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be a positive integer")
    if args.mode == "test":
        if args.infer_dir or args.collections:
            raise ValueError("--infer-dir and --collections apply only to --mode infer")
        input_root = dataset
        images, ground_truth = read_voc_split(dataset, args.split)
        annotation_paths = {image: annotation for image, annotation in split_records(dataset, args.split)}
    else:
        if args.collections:
            input_root = dataset
            images = collection_images(dataset, args.collections)
        else:
            if not args.infer_dir:
                raise ValueError("--mode infer requires --infer-dir or --collections")
            input_root = Path(args.infer_dir).resolve()
            if not input_root.is_dir():
                raise FileNotFoundError(f"Inference directory not found: {input_root}")
            images = sorted(path.resolve() for path in input_root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
        ground_truth, annotation_paths = None, {}
    if args.limit:
        images = images[:args.limit]
    if not images:
        raise ValueError("No input images found")
    keys = [image.relative_to(input_root).as_posix() for image in images]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate input image paths")
    if ground_truth is not None:
        ground_truth = {key: ground_truth[key] for key in keys}

    import paddle
    from ppdet.core.workspace import create, load_config
    from ppdet.engine import Trainer

    if args.device == "gpu" and not paddle.is_compiled_with_cuda():
        raise RuntimeError("GPU requested but this Paddle installation has no CUDA support")
    paddle.set_device(args.device)
    cfg = load_config(str(config))
    validate_model_config(args.model, cfg)
    cfg.weights = str(weights)
    cfg.use_gpu = args.device == "gpu"
    cfg.worker_num = 0
    cfg.TestDataset.dataset_dir = str(dataset)
    cfg.TestDataset.anno_path = str(labels_json)
    cfg.TestDataset.sample_num = -1
    trainer = Trainer(cfg, mode="test")
    trainer.load_weights(str(weights))
    trainer.dataset.set_images([str(image) for image in images])
    trainer.model.eval()
    loader = create("TestReader")(trainer.dataset, 0)
    imid2path = trainer.dataset.get_imid2path()
    predictions = {}
    with paddle.no_grad():
        for data in loader:
            outs = trainer.model(data)
            batch_data = data[0] if isinstance(data, (list, tuple)) else data
            batch = batch_predictions(batch_data["im_id"].numpy().reshape(-1).tolist(),
                                      outs["bbox_num"].numpy().reshape(-1).tolist(),
                                      outs["bbox"].numpy().tolist(), imid2path, input_root)
            if set(predictions).intersection(batch):
                raise ValueError("Reader returned an image more than once")
            predictions.update(batch)
    if set(predictions) != set(keys):
        raise RuntimeError("Reader omitted or added images; refusing incomplete predictions")
    predictions = {key: predictions[key] for key in keys}
    files = [{"path": key, "sha256": sha256(image)} for key, image in zip(keys, images)]
    annotations = [{"path": annotation_paths[image].relative_to(dataset).as_posix(), "sha256": sha256(annotation_paths[image])}
                   for image in images if image in annotation_paths]
    manifest_hash = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    metadata = {"model": args.model, "mode": args.mode, "split": args.split if args.mode == "test" else None,
                "created_utc": datetime.now(timezone.utc).isoformat(), "input_path": str(input_root),
                "n_images": len(images), "limit": args.limit, "min_score": 0.0,
                "architecture": cfg.architecture,
                "score_policy": "All model-postprocessed detections; no additional confidence filtering",
                "config": str(config), "config_sha256": sha256(config),
                "config_files": {str(path): digest for path, digest in closure.items()},
                "weights": str(weights), "weights_sha256": sha256(weights),
                "labels_sha256": sha256(dataset / "labels.txt"), "infer_labels_sha256": sha256(labels_json),
                "files_sha256": manifest_hash, "files": files, "annotations": annotations,
                "device": args.device, "paddle_version": paddle.__version__, "python_version": platform.python_version()}
    if args.mode == "test":
        metadata["split_sha256"] = sha256(dataset / (args.split + "_list.txt"))
    if args.collections:
        metadata["collections_manifest"] = str(Path(args.collections).resolve())
        metadata["collections_manifest_sha256"] = sha256(args.collections)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "predictions.json", predictions)
    metadata["predictions_sha256"] = sha256(output / "predictions.json")
    _write_json(output / "predictions.meta.json", metadata)
    if ground_truth is not None:
        reports = threshold_ablation(predictions, ground_truth, args.model)
        f1_report = {**reports["0.5"],
                     "source_predictions_sha256": metadata["predictions_sha256"],
                     "source_weights_sha256": metadata["weights_sha256"],
                     "source_split_sha256": metadata.get("split_sha256")}
        _write_json(output / "per_class_f1.json", f1_report)
        _write_json(output / "threshold_ablation.json", reports)
    print(f"Saved {len(images)} images to {output}")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("frcn", "ppyoloe", "rtdetr"))
    for name in ("config", "weights", "dataset", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--mode", required=True, choices=("test", "infer"))
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--device", default="cpu", choices=("cpu", "gpu"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--infer-dir")
    source.add_argument("--collections", help="Manifest declaring village and ruins folders under --dataset")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    try:
        run(args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"daci.detection: {error}\n")


if __name__ == "__main__":
    main()
