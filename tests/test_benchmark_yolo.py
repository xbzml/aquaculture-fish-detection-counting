from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "benchmark_yolo.py"
MODEL = PROJECT_ROOT / "models" / "yolov8n.pt"


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=PROJECT_ROOT,
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
    )


class BenchmarkYoloCliTests(unittest.TestCase):
    def test_rejects_model_without_label(self) -> None:
        result = run_cli("--model", str(MODEL))

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("LABEL=PATH", result.stderr)

    def test_rejects_missing_model(self) -> None:
        result = run_cli("--model", "missing=models/does-not-exist.pt")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Model weight not found", result.stderr)

    def test_rejects_missing_image_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            model_path = Path(temporary_dir) / "dummy_model.pt"
            model_path.write_bytes(b"dummy")
            result = run_cli(
                "--model",
                f"yolov8n={model_path}",
                "--images",
                "does-not-exist",
            )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Image directory not found", result.stderr)


if __name__ == "__main__":
    unittest.main()
