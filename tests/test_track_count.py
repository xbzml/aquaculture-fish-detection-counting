from __future__ import annotations

import csv
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "track_count.py"
MODEL = PROJECT_ROOT / "models" / "best.pt"
TRACKER = PROJECT_ROOT / "config" / "bytetrack_fish.yaml"
VIDEO = (
    PROJECT_ROOT.parent
    / "实验数据"
    / "测试视频"
    / "实验视频"
    / "pond_fish_portrait.mp4"
)

spec = importlib.util.spec_from_file_location("track_count", SCRIPT)
assert spec is not None and spec.loader is not None
track_count = importlib.util.module_from_spec(spec)
spec.loader.exec_module(track_count)


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=PROJECT_ROOT,
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
    )


class TrackCountUnitTests(unittest.TestCase):
    def test_parse_sample_times_sorts_and_deduplicates(self) -> None:
        self.assertEqual(
            track_count.parse_sample_times("5.0, 2.5,5.0"),
            [2.5, 5.0],
        )

    def test_stable_track_filter_removes_short_tracks(self) -> None:
        frame_records = [
            {"frame_index": 0, "boxes": [{"track_id": 1, "bbox": [0, 0, 2, 2], "confidence": 0.8}]},
            {"frame_index": 1, "boxes": [{"track_id": 1, "bbox": [0, 0, 2, 2], "confidence": 0.9}]},
            {"frame_index": 2, "boxes": [
                {"track_id": 1, "bbox": [0, 0, 2, 2], "confidence": 0.8},
                {"track_id": 9, "bbox": [1, 1, 3, 3], "confidence": 0.7},
            ]},
        ]

        tracks = track_count.compute_track_stats(frame_records, fps=30.0)
        stable_ids = track_count.apply_stable_filter(
            frame_records,
            tracks,
            min_track_frames=3,
        )

        self.assertEqual(stable_ids, {1})
        self.assertEqual(frame_records[-1]["stable_track_ids"], [1])
        self.assertEqual(frame_records[-1]["stable_count"], 1)
        self.assertEqual(tracks[1]["observed_frames"], 3)

    def test_nearest_sample_frame_respects_video_bounds(self) -> None:
        samples = track_count.nearest_sample_frames([0.0, 1.0, 99.0], 10.0, 15)

        self.assertEqual([sample["frame_index"] for sample in samples], [0, 10, 14])

    def test_tracks_csv_excludes_internal_fields(self) -> None:
        track = {
            "track_id": 1,
            "first_frame": 0,
            "last_frame": 2,
            "observed_frames": 3,
            "duration_seconds": 1.0,
            "mean_confidence": 0.8,
            "max_confidence": 0.9,
            "start_x": 1.0,
            "start_y": 2.0,
            "end_x": 2.0,
            "end_y": 3.0,
            "confidence_sum": 2.4,
        }
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "tracks.csv"
            track_count.write_tracks_csv(path, {1: track}, {1})
            with path.open(encoding="utf-8-sig", newline="") as stream:
                row = next(csv.DictReader(stream))

        self.assertEqual(row["track_id"], "1")
        self.assertEqual(row["stable"], "true")

    def test_quality_summary_flags_large_boxes(self) -> None:
        frame_records = [
            {
                "frame_index": 0,
                "boxes": [
                    {
                        "track_id": 1,
                        "bbox": [0, 0, 80, 80],
                        "confidence": 0.9,
                    }
                ],
            }
        ]

        quality = track_count.summarize_detection_quality(
            frame_records,
            width=100,
            height=100,
        )

        self.assertIn("boxes_over_quarter_frame", quality["flags"])
        self.assertEqual(quality["total_boxes"], 1)

    def test_resolves_two_stage_bytetrack_thresholds(self) -> None:
        detector_conf, effective = track_count.resolve_tracker_thresholds(
            {
                "tracker_type": "bytetrack",
                "track_low_thresh": 0.10,
                "track_high_thresh": 0.25,
                "new_track_thresh": 0.25,
            },
            0.25,
        )

        self.assertAlmostEqual(detector_conf, 0.10)
        self.assertAlmostEqual(effective["track_low_thresh"], 0.10)
        self.assertAlmostEqual(effective["track_high_thresh"], 0.25)
        self.assertAlmostEqual(effective["new_track_thresh"], 0.25)

    def test_rejects_conf_below_tracker_low_threshold(self) -> None:
        with self.assertRaises(ValueError):
            track_count.resolve_tracker_thresholds(
                {
                    "tracker_type": "bytetrack",
                    "track_low_thresh": 0.10,
                    "track_high_thresh": 0.25,
                    "new_track_thresh": 0.25,
                },
                0.05,
            )

    def test_video_writer_selects_available_codec(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "test.mp4"
            writer, codec = track_count.open_video_writer(
                path,
                fps=10.0,
                size=(64, 64),
                preferred_codec="avc1",
            )
            writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
            writer.release()
            self.assertIn(codec, {"avc1", "H264", "mp4v"})
            self.assertTrue(path.is_file())
            capture = cv2.VideoCapture(str(path))
            success, frame = capture.read()
            capture.release()
            self.assertTrue(success)
            self.assertEqual(frame.shape, (64, 64, 3))


class TrackCountCliTests(unittest.TestCase):
    def test_rejects_missing_video(self) -> None:
        result = run_cli(
            "--model",
            str(MODEL),
            "--tracker",
            str(TRACKER),
            "--source",
            "does-not-exist.mp4",
            "--name",
            "missing_video",
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Video not found", result.stderr)

    def test_rejects_non_bytetrack_config(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            invalid_tracker = Path(temporary_dir) / "tracker.yaml"
            invalid_tracker.write_text(
                "tracker_type: botsort\n",
                encoding="utf-8",
            )
            result = run_cli(
                "--model",
                str(MODEL),
                "--tracker",
                str(invalid_tracker),
                "--source",
                str(VIDEO),
                "--name",
                "wrong_tracker",
            )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("tracker_type: bytetrack", result.stderr)

    def test_rejects_invalid_video_codec(self) -> None:
        result = run_cli(
            "--model",
            str(MODEL),
            "--tracker",
            str(TRACKER),
            "--source",
            str(VIDEO),
            "--name",
            "invalid_codec",
            "--video-codec",
            "libx264",
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("exactly four characters", result.stderr)


if __name__ == "__main__":
    unittest.main()
