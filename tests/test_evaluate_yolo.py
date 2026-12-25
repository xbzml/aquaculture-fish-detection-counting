from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "evaluate_yolo.py"
MODEL = PROJECT_ROOT / "models" / "does-not-exist.pt"

spec = importlib.util.spec_from_file_location("evaluate_yolo", SCRIPT)
assert spec is not None and spec.loader is not None
evaluate_yolo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate_yolo)


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=PROJECT_ROOT,
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
    )


class EvaluateYoloCliTests(unittest.TestCase):
    def test_rejects_missing_model(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            image_dir = root / "images" / "test"
            label_dir = root / "labels" / "test"
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            (image_dir / "frame.jpg").write_bytes(b"image")
            (label_dir / "frame.txt").write_text(
                "0 0.5 0.5 0.2 0.2\n",
                encoding="utf-8",
            )
            data_path = root / "data.yaml"
            data_path.write_text(
                "path: .\ntest: images/test\nnames:\n  0: fish\n",
                encoding="utf-8",
            )
            result = run_cli(
                "--model",
                "models/does-not-exist.pt",
                "--data",
                str(data_path),
            )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Model weight not found", result.stderr)

    def test_rejects_missing_dataset_split(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            invalid_data = Path(temporary_dir) / "data.yaml"
            invalid_data.write_text(
                "path: .\ntrain: images/train\nnames:\n  0: fish\n",
                encoding="utf-8",
            )
            result = run_cli(
                "--model",
                str(MODEL),
                "--data",
                str(invalid_data),
            )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("split: test", result.stderr)

    def test_rejects_invalid_output_name(self) -> None:
        result = run_cli(
            "--model",
            str(MODEL),
            "--data",
            "does-not-exist.yaml",
            "--name",
            "invalid name",
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("name may contain only", result.stderr)

    def test_rejects_unlabeled_images(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            image_dir = root / "images" / "test"
            label_dir = root / "labels" / "test"
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            (image_dir / "frame.jpg").write_bytes(b"not-an-image")
            data_path = root / "data.yaml"
            data_path.write_text(
                "path: .\ntest: images/test\nnames:\n  0: fish\n",
                encoding="utf-8",
            )
            result = run_cli(
                "--model",
                str(MODEL),
                "--data",
                str(data_path),
            )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("images without labels", result.stderr)

    def test_validates_and_summarizes_multiple_split_directories(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            for source in ("source", "domain"):
                image_dir = root / source / "images" / "val"
                label_dir = root / source / "labels" / "val"
                image_dir.mkdir(parents=True)
                label_dir.mkdir(parents=True)
                (image_dir / "frame.jpg").write_bytes(b"image")
                (label_dir / "frame.txt").write_text(
                    "0 0.5 0.5 0.2 0.2\n",
                    encoding="utf-8",
                )
            data_path = root / "mixed.yaml"
            data_path.write_text(
                "path: .\n"
                "val:\n"
                "  - source/images/val\n"
                "  - domain/images/val\n"
                "names:\n"
                "  0: fish\n",
                encoding="utf-8",
            )

            dataset_root, split_paths = evaluate_yolo.validate_data_config(
                data_path,
                "val",
            )
            summary = evaluate_yolo.summarize_split(split_paths)

        self.assertEqual(len(split_paths), 2)
        self.assertEqual(summary["images"], 2)
        self.assertEqual(summary["label_files"], 2)
        self.assertEqual(summary["annotated_instances"], 2)


if __name__ == "__main__":
    unittest.main()
