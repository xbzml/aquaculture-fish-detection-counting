from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "evaluate_tiling.py"
MODEL = PROJECT_ROOT / "models" / "best_video_adapted.pt"
DATA = (
    PROJECT_ROOT.parent
    / "实验数据"
    / "视频域数据集_curated"
    / "data_pond_val.yaml"
)

spec = importlib.util.spec_from_file_location("evaluate_tiling", SCRIPT)
assert spec is not None and spec.loader is not None
evaluate_tiling = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate_tiling)


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=PROJECT_ROOT,
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
    )


class EvaluateTilingUnitTests(unittest.TestCase):
    def test_tile_origins_cover_image_with_overlap(self) -> None:
        origins = evaluate_tiling.tile_origins(720, 1270, 0.20)
        self.assertEqual(origins, [(0, 0), (216, 0), (0, 381), (216, 381)])
        tile_w = round(720 * 0.70)
        tile_h = round(1270 * 0.70)
        self.assertGreater(2 * tile_w - 720, 0)
        self.assertGreater(2 * tile_h - 1270, 0)

    def test_box_iou_matrix(self) -> None:
        boxes_a = np.asarray([[0, 0, 10, 10], [10, 0, 20, 10]], dtype=np.float32)
        boxes_b = np.asarray([[0, 0, 10, 10], [0, 10, 10, 20]], dtype=np.float32)
        matrix = evaluate_tiling.box_iou_matrix(boxes_a, boxes_b)
        self.assertEqual(matrix.shape, (2, 2))
        self.assertAlmostEqual(float(matrix[0, 0]), 1.0, places=6)
        self.assertAlmostEqual(float(matrix[0, 1]), 0.0, places=6)
        self.assertAlmostEqual(float(matrix[1, 1]), 0.0, places=6)

    def test_load_ground_truth_converts_xywh_to_xyxy(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            label = Path(temporary_dir) / "sample.txt"
            label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            boxes = evaluate_tiling.load_ground_truth(label, 100, 100)
        np.testing.assert_allclose(boxes, [[40, 40, 60, 60]], rtol=0, atol=1e-6)

    def test_detection_metrics_perfect_prediction(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            label = Path(temporary_dir) / "sample.txt"
            label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            image = np.zeros((100, 100, 3), dtype=np.uint8)
            images = [(Path("sample.jpg"), image, label, (100, 100))]
            prediction = (
                np.asarray([[40, 40, 60, 60]], dtype=np.float32),
                np.asarray([0.9], dtype=np.float32),
            )
            metrics = evaluate_tiling.detection_metrics(images, [prediction])
        self.assertAlmostEqual(metrics["precision"], 1.0, places=6)
        self.assertAlmostEqual(metrics["recall"], 1.0, places=6)
        self.assertAlmostEqual(metrics["map50"], 1.0, places=6)
        self.assertAlmostEqual(metrics["map50_95"], 1.0, places=6)


class EvaluateTilingCliTests(unittest.TestCase):
    def test_rejects_invalid_tile_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            output = Path(temporary_dir) / "output"
            result = run_cli(
                "--model", str(MODEL),
                "--data", str(DATA),
                "--output", str(output),
                "--tile-overlap", "0.6",
            )
        self.assertEqual(result.returncode, 2)
        self.assertIn("tile-overlap", result.stderr)

    def test_rejects_invalid_merge_iou(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            output = Path(temporary_dir) / "output"
            result = run_cli(
                "--model", str(MODEL),
                "--data", str(DATA),
                "--output", str(output),
                "--merge-iou", "1.2",
            )
        self.assertEqual(result.returncode, 2)
        self.assertIn("merge-iou", result.stderr)

    def test_refuses_existing_output_without_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            output = Path(temporary_dir) / "output"
            output.mkdir()
            result = run_cli(
                "--model", str(MODEL),
                "--data", str(DATA),
                "--output", str(output),
            )
        self.assertEqual(result.returncode, 2)
        self.assertIn("already exists", result.stderr)


if __name__ == "__main__":
    unittest.main()
