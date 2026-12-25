from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "train_yolo.py"


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=PROJECT_ROOT,
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
    )


def make_training_dataset(root: Path) -> Path:
    for split in ("train", "val"):
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        (image_dir / "frame.jpg").write_bytes(b"image")
        (label_dir / "frame.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n",
            encoding="utf-8",
        )
    data_path = root / "data.yaml"
    data_path.write_text(
        "path: .\ntrain: images/train\nval: images/val\nnames:\n  0: fish\n",
        encoding="utf-8",
    )
    return data_path


def make_dummy_model(root: Path) -> Path:
    path = root / "dummy_model.pt"
    path.write_bytes(b"dummy-model")
    return path


class TrainYoloCliTests(unittest.TestCase):
    def test_dry_run_reports_fixed_smoke_test_options(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            data_path = make_training_dataset(root)
            model_path = make_dummy_model(root)
            result = run_cli(
                "--dry-run",
                "--model",
                str(model_path),
                "--data",
                str(data_path),
                "--name",
                "smoke_test",
                "--epochs",
                "1",
                "--fraction",
                "0.1",
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        options = json.loads(result.stdout)
        self.assertEqual(options["epochs"], 1)
        self.assertEqual(options["fraction"], 0.1)
        self.assertEqual(options["imgsz"], 640)
        self.assertEqual(options["batch"], 8)
        self.assertEqual(options["seed"], 42)
        self.assertEqual(options["patience"], 15)
        self.assertEqual(options["optimizer"], "auto")
        self.assertEqual(options["lr0"], 0.01)
        self.assertIsNone(options["freeze"])
        self.assertEqual(options["device"], "0")
        self.assertEqual(options["name"], "smoke_test")
        self.assertEqual(options["dataset_root"], str(root.resolve()))
        self.assertEqual(options["dataset_names"], {"0": "fish"})

    def test_dry_run_rejects_missing_data_file(self) -> None:
        result = run_cli(
            "--dry-run",
            "--name",
            "missing_data",
            "--data",
            "does-not-exist.yaml",
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Data config not found", result.stderr)

    def test_dry_run_rejects_dataset_without_fish_class(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            invalid_data = Path(temporary_dir) / "data.yaml"
            invalid_data.write_text(
                "path: .\ntrain: images/train\nnames:\n  0: dog\n",
                encoding="utf-8",
            )
            result = run_cli(
                "--dry-run",
                "--name",
                "wrong_class",
                "--data",
                str(invalid_data),
            )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("fish", result.stderr)

    def test_dry_run_rejects_data_yaml_with_missing_split_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            invalid_data = root / "data.yaml"
            invalid_data.write_text(
                "path: .\ntrain: images/train\nval: images/val\nnames:\n  0: fish\n",
                encoding="utf-8",
            )
            result = run_cli(
                "--dry-run",
                "--name",
                "missing_paths",
                "--data",
                str(invalid_data),
            )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Dataset split directory not found", result.stderr)

    def test_dry_run_accepts_domain_adaptation_options(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            data_path = make_training_dataset(root)
            model_path = make_dummy_model(root)
            result = run_cli(
                "--dry-run",
                "--model",
                str(model_path),
                "--data",
                str(data_path),
                "--name",
                "video_adaptation",
                "--optimizer",
                "AdamW",
                "--lr0",
                "0.001",
                "--freeze",
                "10",
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        options = json.loads(result.stdout)
        self.assertEqual(options["optimizer"], "AdamW")
        self.assertEqual(options["lr0"], 0.001)
        self.assertEqual(options["freeze"], 10)

    def test_dry_run_rejects_invalid_learning_rate(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            data_path = make_training_dataset(root)
            model_path = make_dummy_model(root)
            result = run_cli(
                "--dry-run",
                "--model",
                str(model_path),
                "--data",
                str(data_path),
                "--name",
                "invalid_lr",
                "--lr0",
                "0",
            )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("lr0", result.stderr)

    def test_dry_run_accepts_multiple_split_directories(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            model_path = make_dummy_model(root)
            for relative in (
                "source/images/train",
                "source/labels/train",
                "source/images/val",
                "source/labels/val",
                "domain/images/train",
                "domain/labels/train",
                "domain/images/val",
                "domain/labels/val",
            ):
                (root / relative).mkdir(parents=True)
            data_path = root / "mixed.yaml"
            data_path.write_text(
                "path: .\n"
                "train:\n"
                "  - source/images/train\n"
                "  - domain/images/train\n"
                "val:\n"
                "  - source/images/val\n"
                "  - domain/images/val\n"
                "names:\n"
                "  0: fish\n",
                encoding="utf-8",
            )

            result = run_cli(
                "--dry-run",
                "--model",
                str(model_path),
                "--name",
                "mixed_domains",
                "--data",
                str(data_path),
                "--allow-unlabeled",
            )

        self.assertEqual(result.returncode, 0, result.stderr)

    def test_refuses_unlabeled_images_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            model_path = make_dummy_model(root)
            for split in ("train", "val"):
                image_dir = root / "images" / split
                image_dir.mkdir(parents=True)
                (root / "labels" / split).mkdir(parents=True)
                (image_dir / "frame.jpg").write_bytes(b"image")
            data_path = root / "data.yaml"
            data_path.write_text(
                "path: .\ntrain: images/train\nval: images/val\n"
                "names:\n  0: fish\n",
                encoding="utf-8",
            )

            rejected = run_cli(
                "--dry-run",
                "--model",
                str(model_path),
                "--name",
                "unlabeled_rejected",
                "--data",
                str(data_path),
            )
            allowed = run_cli(
                "--dry-run",
                "--model",
                str(model_path),
                "--name",
                "unlabeled_allowed",
                "--data",
                str(data_path),
                "--allow-unlabeled",
            )

        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn("no label file", rejected.stderr)
        self.assertEqual(allowed.returncode, 0, allowed.stderr)


if __name__ == "__main__":
    unittest.main()
