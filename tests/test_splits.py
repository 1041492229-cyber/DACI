import shutil
import unittest
from pathlib import Path

from daci.splits import generate_split


class SplitGenerationTests(unittest.TestCase):
    def test_seeded_split_is_deterministic_and_preserves_annotation_pairs(self):
        root = Path(__file__).resolve().parent / "split_fixture"
        shutil.rmtree(root, ignore_errors=True)
        try:
            images = root / "JPEGImages"
            annotations = root / "Annotations"
            images.mkdir(parents=True)
            annotations.mkdir(parents=True)
            labels = ("roof", "chimney", "window") * 10
            for index, label in enumerate(labels):
                (images / f"img_{index:02d}.jpg").write_bytes(b"image")
                (annotations / f"img_{index:02d}.xml").write_text(
                    f"<annotation><object><name>{label}</name></object></annotation>",
                    encoding="utf-8",
                )
            first = generate_split(root, root / "out_a", seed=42, fractions=(0.8, 0.1, 0.1))
            second = generate_split(root, root / "out_b", seed=42, fractions=(0.8, 0.1, 0.1))
            self.assertEqual(first["splits"], second["splits"])
            self.assertEqual(first["counts"], {"train": 24, "val": 3, "test": 3})
            for split in ("train", "val", "test"):
                lines = (root / "out_a" / f"{split}_list.txt").read_text(encoding="utf-8").splitlines()
                self.assertTrue(all(len(line.split()) == 2 for line in lines))
        finally:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
