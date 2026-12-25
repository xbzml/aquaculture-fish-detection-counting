from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "validate_yolo_labels.py"
spec = importlib.util.spec_from_file_location("validate_yolo_labels", SCRIPT)
assert spec is not None and spec.loader is not None
validator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validator)


class ValidateYoloLabelsTests(unittest.TestCase):
    def test_valid_dataset_passes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            for split in ("train", "val", "test"):
                image_dir = root / "images" / split
                label_dir = root / "labels" / split
                image_dir.mkdir(parents=True)
                label_dir.mkdir(parents=True)
                (image_dir / "frame.jpg").write_bytes(b"image")
                (label_dir / "frame.txt").write_text(
                    "0 0.5 0.5 0.2 0.2\n",
                    encoding="utf-8",
                )
            (root / "data.yaml").write_text(
                "path: .\ntrain: images/train\nval: images/val\n"
                "test: images/test\nnames:\n  0: fish\n",
                encoding="utf-8",
            )

            report = validator.validate(root, ["train", "val", "test"])

        self.assertTrue(report["valid"])
        self.assertEqual(
            sum(split["boxes"] for split in report["splits"].values()),
            3,
        )

    def test_missing_label_file_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            for split in ("train", "val"):
                (root / "images" / split).mkdir(parents=True)
                (root / "labels" / split).mkdir(parents=True)
                (root / "images" / split / "frame.jpg").write_bytes(b"image")
            (root / "labels" / "train" / "frame.txt").write_text(
                "0 0.5 0.5 0.2 0.2\n",
                encoding="utf-8",
            )
            (root / "data.yaml").write_text(
                "path: .\ntrain: images/train\nval: images/val\n"
                "names:\n  0: fish\n",
                encoding="utf-8",
            )

            report = validator.validate(root, ["train", "val"])

        self.assertFalse(report["valid"])
        self.assertTrue(
            any("Missing label file" in error for error in report["errors"])
        )

    def test_missing_requested_split_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            for split in ("train", "val"):
                (root / "images" / split).mkdir(parents=True)
                (root / "labels" / split).mkdir(parents=True)
            (root / "data.yaml").write_text(
                "path: .\ntrain: images/train\nval: images/val\n"
                "names:\n  0: fish\n",
                encoding="utf-8",
            )

            report = validator.validate(root, ["train", "val", "test"])

        self.assertFalse(report["valid"])
        self.assertTrue(
            any("missing required split: test" in error for error in report["errors"])
        )

    def test_rejects_out_of_bounds_box(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "frame.txt"
            path.write_text("0 0.95 0.5 0.2 0.2\n", encoding="utf-8")

            _, errors = validator.parse_label_file(path, class_count=1)

        self.assertTrue(any("outside the image" in error for error in errors))

    def test_rejects_invalid_class_id(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "frame.txt"
            path.write_text("2 0.5 0.5 0.2 0.2\n", encoding="utf-8")

            _, errors = validator.parse_label_file(path, class_count=1)

        self.assertTrue(any("class id 2 is out of range" in error for error in errors))

    def test_rejects_non_five_column_label(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "frame.txt"
            path.write_text("0 0.5 0.5\n", encoding="utf-8")

            _, errors = validator.parse_label_file(path, class_count=1)

        self.assertTrue(any("expected 5 values" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
