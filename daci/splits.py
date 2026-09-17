"""Deterministic stratified Pascal-VOC split generation for the paper dataset."""

from __future__ import annotations

import argparse
import json
import random
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path


VALID_LABELS = ("detached chimney", "gable roof", "ornamental south-facing window")


def _labels(annotation: Path) -> list[str]:
    root = ET.parse(annotation).getroot()
    return [
        (node.findtext("name") or "").strip()
        for node in root.findall("object")
        if (node.findtext("name") or "").strip() in VALID_LABELS
    ]


def _dominant(values: list[str]) -> str:
    if not values:
        return "empty"
    return Counter(values).most_common(1)[0][0]


def generate_split(dataset: Path, output: Path, seed: int = 42,
                   fractions: tuple[float, float, float] = (0.8, 0.1, 0.1)) -> dict:
    """Generate deterministic train/val/test lists from paired JPEG/XML files."""
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    if abs(sum(fractions) - 1.0) > 1e-9 or any(value <= 0 for value in fractions):
        raise ValueError("fractions must be positive and sum to one")
    images = {path.stem: path for path in (dataset / "JPEGImages").glob("*")
              if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg", ".png")}
    annotations = {path.stem: path for path in (dataset / "Annotations").glob("*.xml") if path.is_file()}
    stems = sorted(set(images) & set(annotations))
    if not stems:
        raise ValueError("No paired images and annotations found")
    groups: dict[str, list[str]] = defaultdict(list)
    labels_by_stem: dict[str, list[str]] = {}
    for stem in stems:
        labels = _labels(annotations[stem])
        labels_by_stem[stem] = labels
        groups[_dominant(labels)].append(stem)

    rng = random.Random(seed)
    split_stems = {"train": [], "val": [], "test": []}
    # Preserve first-seen group order: this matches the historical generator
    # and therefore reproduces the published seed-42 lists byte-for-byte.
    for group in groups:
        members = list(groups[group])
        rng.shuffle(members)
        n_train = int(round(len(members) * fractions[0]))
        n_val = int(round(len(members) * fractions[1]))
        n_train = min(n_train, len(members))
        n_val = min(n_val, len(members) - n_train)
        split_stems["train"].extend(members[:n_train])
        split_stems["val"].extend(members[n_train:n_train + n_val])
        split_stems["test"].extend(members[n_train + n_val:])

    output.mkdir(parents=True, exist_ok=True)
    for split, members in split_stems.items():
        with (output / f"{split}_list.txt").open("w", encoding="utf-8", newline="\n") as handle:
            for stem in sorted(members):
                image = images[stem].relative_to(dataset).as_posix()
                annotation = annotations[stem].relative_to(dataset).as_posix()
                handle.write(f"{image} {annotation}\n")

    class_counts = {
        split: dict(Counter(label for stem in members for label in labels_by_stem[stem]))
        for split, members in split_stems.items()
    }
    report = {
        "seed": seed,
        "fractions": list(fractions),
        "paired_images": len(stems),
        "unpaired_images": sorted(set(images) - set(annotations)),
        "unpaired_annotations": sorted(set(annotations) - set(images)),
        "counts": {split: len(members) for split, members in split_stems.items()},
        "dominant_groups": {group: len(members) for group, members in sorted(groups.items())},
        "class_counts": class_counts,
        "splits": {split: sorted(members) for split, members in split_stems.items()},
    }
    (output / "split_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    result = generate_split(args.dataset, args.output, seed=args.seed)
    print(json.dumps({key: result[key] for key in ("seed", "paired_images", "counts")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
