from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXTRACT_SCRIPT = PROJECT_ROOT / "scripts" / "extract_video_domain_frames.py"
ANALYZE_SCRIPT = PROJECT_ROOT / "scripts" / "analyze_video_frames.py"
MODEL = PROJECT_ROOT / "models" / "does-not-exist.pt"

spec = importlib.util.spec_from_file_location(
    "track_count_safe_io",
    PROJECT_ROOT / "scripts" / "track_count.py",
)
assert spec is not None and spec.loader is not None
track_count = importlib.util.module_from_spec(spec)
spec.loader.exec_module(track_count)

extract_spec = importlib.util.spec_from_file_location(
    "extract_video_domain_frames",
    EXTRACT_SCRIPT,
)
assert extract_spec is not None and extract_spec.loader is not None
extract_frames_module = importlib.util.module_from_spec(extract_spec)
extract_spec.loader.exec_module(extract_frames_module)

analyze_spec = importlib.util.spec_from_file_location(
    "analyze_video_frames",
    ANALYZE_SCRIPT,
)
assert analyze_spec is not None and analyze_spec.loader is not None
analyze_module = importlib.util.module_from_spec(analyze_spec)
analyze_spec.loader.exec_module(analyze_module)


def run_cli(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=PROJECT_ROOT,
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
    )


class VideoDomainTests(unittest.TestCase):
    def test_extracts_temporally_separated_splits(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            video_path = root / "source.mp4"
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                10.0,
                (64, 64),
            )
            self.assertTrue(writer.isOpened())
            for value in range(30):
                frame = np.full((64, 64, 3), value * 8, dtype=np.uint8)
                writer.write(frame)
            writer.release()
            output_dir = root / "视频域"

            result = run_cli(
                EXTRACT_SCRIPT,
                "--video",
                f"demo={video_path}",
                "--output",
                str(output_dir),
                "--train-count",
                "3",
                "--val-count",
                "2",
                "--test-count",
                "2",
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads(
                (output_dir / "manifest.json").read_text(encoding="utf-8")
            )
            frames = manifest["frames"]
            self.assertEqual(len(frames), 7)
            split_frames = {
                split: {
                    item["source_frame"]
                    for item in frames
                    if item["split"] == split
                }
                for split in ("train", "val", "test")
            }
            self.assertFalse(split_frames["train"] & split_frames["val"])
            self.assertFalse(split_frames["train"] & split_frames["test"])
            self.assertFalse(split_frames["val"] & split_frames["test"])
            self.assertTrue((output_dir / "data.yaml").is_file())
            self.assertEqual(
                len(list((output_dir / "labels" / "train").glob("*.txt"))),
                0,
            )

    def test_safe_image_helpers_support_chinese_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "鱼类帧.jpg"
            image = np.full((32, 32, 3), 127, dtype=np.uint8)
            track_count.write_image_safely(path, image)
            data = np.fromfile(path, dtype=np.uint8)
            loaded = cv2.imdecode(data, cv2.IMREAD_COLOR)

        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.shape, (32, 32, 3))

    def test_analyzer_rejects_missing_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            result = run_cli(
                ANALYZE_SCRIPT,
                "--model",
                str(MODEL),
                "--dataset",
                temporary_dir,
                "--name",
                "missing_manifest",
            )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Dataset manifest not found", result.stderr)

    def test_analyzer_rejects_unsafe_name(self) -> None:
        result = run_cli(
            ANALYZE_SCRIPT,
            "--model",
            str(MODEL),
            "--name",
            r"..\outside",
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("name may contain only", result.stderr)

    def test_analyzer_summary_contains_per_scene_counts(self) -> None:
        rows = [
            {
                "video": "pond",
                "box_count": 2,
                "mean_confidence": 0.5,
                "mean_box_area_ratio": 0.02,
            },
            {
                "video": "pond",
                "box_count": 0,
                "mean_confidence": 0.0,
                "mean_box_area_ratio": 0.0,
            },
            {
                "video": "trout",
                "box_count": 1,
                "mean_confidence": 0.4,
                "mean_box_area_ratio": 0.03,
            },
        ]

        summary = analyze_module.summarize(rows)

        self.assertEqual(summary["pond"]["images"], 2)
        self.assertEqual(summary["pond"]["images_with_detections"], 1)
        self.assertEqual(summary["pond"]["total_boxes"], 2)
        self.assertEqual(summary["trout"]["total_boxes"], 1)

    def test_rejects_nonpositive_video_fps(self) -> None:
        with self.assertRaisesRegex(ValueError, "FPS"):
            extract_frames_module.validate_video_metadata(
                fps=0.0,
                width=640,
                height=480,
                frame_count=30,
            )

    def test_failed_extraction_removes_staging_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            video_path = root / "source.mp4"
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                10.0,
                (64, 64),
            )
            for value in range(30):
                writer.write(np.full((64, 64, 3), value * 8, dtype=np.uint8))
            writer.release()
            output_dir = root / "failed_dataset"
            args = Namespace(
                video=[f"demo={video_path}"],
                output=str(output_dir),
                train_count=3,
                val_count=2,
                test_count=2,
            )
            calls = 0

            def fail_after_first_write(path: Path, image: np.ndarray) -> None:
                nonlocal calls
                calls += 1
                if calls > 1:
                    raise RuntimeError("simulated write failure")
                original_write_image(path, image)

            original_write_image = extract_frames_module.write_image
            with mock.patch.object(
                extract_frames_module,
                "write_image",
                side_effect=fail_after_first_write,
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated write failure"):
                    extract_frames_module.extract_frames(args)

            self.assertFalse(output_dir.exists())
            self.assertEqual(list(root.glob(".failed_dataset.*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
