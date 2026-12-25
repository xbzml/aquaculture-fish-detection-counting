from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "track_count.py"
TRACKER = PROJECT_ROOT / "config" / "bytetrack_fish.yaml"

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


def write_test_video(path: Path, frame_count: int = 4, fps: float = 2.0) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        (96, 64),
    )
    if not writer.isOpened():
        raise RuntimeError("Unable to create test video")
    for index in range(frame_count):
        writer.write(np.full((64, 96, 3), 40 + index * 20, dtype=np.uint8))
    writer.release()


class FakeTensor:
    def __init__(self, values: list[object]) -> None:
        self._values = values

    def cpu(self) -> "FakeTensor":
        return self

    def int(self) -> "FakeTensor":
        return FakeTensor([int(value) for value in self._values])

    def tolist(self) -> list[object]:
        return list(self._values)


class FakeBoxes:
    def __init__(self, items: list[tuple[int, int, int, int, float, int | None]]) -> None:
        self.xyxy = FakeTensor([list(item[:4]) for item in items])
        self.conf = FakeTensor([item[4] for item in items])
        ids = [item[5] for item in items]
        self.id = (
            None
            if not items or all(track_id is None for track_id in ids)
            else FakeTensor([int(track_id) for track_id in ids])
        )
        self.cls = FakeTensor([0 for _ in items])

    def __len__(self) -> int:
        return len(self.xyxy.tolist())


class FakeResult:
    def __init__(self, items: list[tuple[int, int, int, int, float, int | None]]) -> None:
        self.boxes = FakeBoxes(items)


class FakeTrackModel:
    def __init__(
        self,
        frame_detections: list[
            list[tuple[int, int, int, int, float, int | None]]
        ],
    ) -> None:
        self.frame_detections = frame_detections
        self.index = 0

    def track(self, _frame, **_kwargs) -> list[FakeResult]:
        items = self.frame_detections[
            min(self.index, len(self.frame_detections) - 1)
        ]
        self.index += 1
        return [FakeResult(items)]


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
                preferred_codec="mp4v",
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

    def test_process_video_core_writes_canonical_summary_and_peak_count(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source = root / "pond.avi"
            write_test_video(source)
            output_dir = root / "result"
            model_path = root / "dummy_model.pt"
            model_path.write_bytes(b"dummy-model")
            model = FakeTrackModel(
                [
                    [
                        (8, 8, 40, 40, 0.9, 1),
                        (42, 8, 74, 40, 0.8, 2),
                    ],
                    [(8, 8, 40, 40, 0.9, 1)],
                    [(8, 8, 40, 40, 0.9, 1)],
                    [],
                ]
            )

            outcome = track_count.process_video_core(
                source=source,
                model_path=model_path,
                tracker_path=TRACKER,
                output_dir=output_dir,
                imgsz=640,
                confidence_threshold=0.25,
                iou_threshold=0.7,
                min_track_seconds=0.5,
                video_codec="mp4v",
                device="cpu",
                max_frames=0,
                sample_times=[],
                model_loader=lambda _path: model,
            )

            self.assertEqual(outcome.output_dir, output_dir.resolve())
            self.assertEqual(outcome.reported_count, 2)
            self.assertEqual(outcome.last_stable_count, 0)
            payload = json.loads(
                (output_dir / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(payload["schema_version"], 2)
            self.assertEqual(payload["counts"]["raw_unique_tracks"], 2)
            self.assertEqual(payload["counts"]["stable_unique_tracks"], 2)
            self.assertEqual(payload["counts"]["peak_stable_count"], 2)
            self.assertEqual(payload["counts"]["last_stable_count"], 0)
            self.assertEqual(payload["counts"]["reported_metric"], "peak_stable_count")
            self.assertEqual(payload["counts"]["reported_count"], 2)
            self.assertEqual(
                payload["track_fragmentation"]["stable_tracks_per_peak_visible"],
                1.0,
            )
            self.assertEqual(
                payload["review_metrics"]["status"],
                "requires_manual_review",
            )


class TrackCountCliTests(unittest.TestCase):
    def test_rejects_missing_video(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            model_path = Path(temporary_dir) / "dummy_model.pt"
            model_path.write_bytes(b"dummy")
            result = run_cli(
                "--model",
                str(model_path),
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
                "models/does-not-exist.pt",
                "--tracker",
                str(invalid_tracker),
                "--source",
                "does-not-exist.mp4",
                "--name",
                "wrong_tracker",
            )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("tracker_type: bytetrack", result.stderr)

    def test_rejects_invalid_video_codec(self) -> None:
        result = run_cli(
            "--model",
            "models/does-not-exist.pt",
            "--tracker",
            str(TRACKER),
            "--source",
            "does-not-exist.mp4",
            "--name",
            "invalid_codec",
            "--video-codec",
            "libx264",
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("exactly four characters", result.stderr)


if __name__ == "__main__":
    unittest.main()
