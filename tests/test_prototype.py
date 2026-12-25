from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QFrame

from app import gui as gui_module
from app.engine import (
    PROJECT_ROOT,
    ProcessingResult,
    ProcessingSettings,
    classify_source,
    create_output_directory,
    process_image,
    process_video,
    resolve_scene,
    scene_notice,
    validate_input_file,
    validate_settings,
)
from app.gui import MainWindow, ProcessingWorker, bgr_to_qimage
from scripts import track_count as track_count_module


APP = QApplication.instance() or QApplication([])
TRACKER = PROJECT_ROOT / "config" / "bytetrack_fish.yaml"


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
    def __init__(self, detections: list[tuple[int, int, int, int, float, int | None]]) -> None:
        self.xyxy = FakeTensor([list(detection[:4]) for detection in detections])
        self.conf = FakeTensor([detection[4] for detection in detections])
        ids = [detection[5] for detection in detections]
        self.id = (
            None
            if not detections or all(track_id is None for track_id in ids)
            else FakeTensor([int(track_id) for track_id in ids])
        )
        self.cls = FakeTensor([0 for _ in detections])

    def __len__(self) -> int:
        return len(self.xyxy.tolist())


class FakeResult:
    def __init__(self, boxes: FakeBoxes) -> None:
        self.boxes = boxes


class FakeModel:
    def __init__(
        self,
        image_detections: list[tuple[int, int, int, int, float, int | None]] | None = None,
        frame_detections: list[list[tuple[int, int, int, int, float, int | None]]] | None = None,
        fail_method: str | None = None,
    ) -> None:
        self.image_detections = image_detections or []
        self.frame_detections = frame_detections or []
        self.fail_method = fail_method
        self.track_index = 0

    def predict(self, source, **_kwargs) -> list[FakeResult]:
        if self.fail_method == "predict":
            raise RuntimeError("模拟检测失败")
        return [FakeResult(FakeBoxes(self.image_detections))]

    def track(self, frame, **_kwargs) -> list[FakeResult]:
        if self.fail_method == "track":
            raise RuntimeError("模拟跟踪失败")
        detections = self.frame_detections[min(self.track_index, len(self.frame_detections) - 1)]
        self.track_index += 1
        return [FakeResult(FakeBoxes(detections))]


def write_test_image(path: Path) -> None:
    image = np.full((64, 96, 3), 120, dtype=np.uint8)
    success, encoded = cv2.imencode(".jpg", image)
    if not success:
        raise RuntimeError("Unable to encode test image")
    encoded.tofile(path)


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
        frame = np.full((64, 96, 3), 40 + index * 25, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def make_settings(
    root: Path,
    **overrides: object,
) -> ProcessingSettings:
    model_path = root / "dummy_model.pt"
    model_path.write_bytes(b"test-model")
    settings = ProcessingSettings(
        model_path=model_path,
        tracker_path=TRACKER,
        device="cpu",
        video_codec="mp4v",
    )
    return replace(settings, **overrides)


class PrototypeEngineTests(unittest.TestCase):
    def test_classify_source_rejects_unsupported_extension(self) -> None:
        self.assertEqual(classify_source(Path("sample.jpg")), "image")
        self.assertEqual(classify_source(Path("sample.mp4")), "video")
        with self.assertRaises(ValueError):
            classify_source(Path("sample.docx"))

    def test_scene_detection_and_notice(self) -> None:
        self.assertEqual(resolve_scene(Path("pond_fish_portrait.mp4")), "pond")
        self.assertEqual(resolve_scene(Path("rainbow_trout_pond.mp4")), "trout")
        self.assertEqual(resolve_scene(Path("whatever.mp4"), "pond"), "pond")
        self.assertIn("保守估计", scene_notice("pond"))
        self.assertIn("ID", scene_notice("trout"))

    def test_validate_input_rejects_empty_and_corrupt_image(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            empty = root / "empty.jpg"
            empty.touch()
            with self.assertRaisesRegex(ValueError, "文件为空"):
                validate_input_file(empty)
            corrupt = root / "corrupt.jpg"
            corrupt.write_bytes(b"not a real image")
            with self.assertRaisesRegex(ValueError, "无法读取"):
                validate_input_file(corrupt)
            corrupt_video = root / "corrupt.mp4"
            corrupt_video.write_bytes(b"not a real video")
            with self.assertRaisesRegex(ValueError, "视频无法读取"):
                validate_input_file(corrupt_video)

    def test_create_output_directory_is_unique(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source = root / "pond sample.jpg"
            first = create_output_directory(root / "out", source)
            second = create_output_directory(root / "out", source)
            self.assertNotEqual(first, second)
            self.assertTrue(first.is_dir())
            self.assertTrue(second.is_dir())

    def test_bgr_to_qimage(self) -> None:
        image = np.zeros((32, 48, 3), dtype=np.uint8)
        qimage = bgr_to_qimage(image)
        self.assertEqual(qimage.width(), 48)
        self.assertEqual(qimage.height(), 32)

    def test_frozen_model_setting_points_to_adapted_model(self) -> None:
        settings = ProcessingSettings()
        self.assertEqual(settings.model_path.name, "best_video_adapted.pt")
        self.assertEqual(settings.imgsz, 640)
        self.assertAlmostEqual(settings.confidence_threshold, 0.25)

    def test_validate_settings_rejects_invalid_numeric_ranges(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            base = make_settings(Path(temporary_dir))
            invalid_cases = (
                ("input size", replace(base, imgsz=31), "输入尺寸"),
                ("confidence", replace(base, confidence_threshold=0.0), "检测置信度"),
                ("iou", replace(base, iou_threshold=1.0), "NMS IoU"),
                ("minimum track duration", replace(base, min_track_seconds=0.0), "最小稳定轨迹"),
            )
            for label, settings, expected_message in invalid_cases:
                with self.subTest(label=label):
                    with self.assertRaisesRegex(ValueError, expected_message):
                        validate_settings(settings)

    def test_process_image_writes_artifacts_and_maps_summary_json(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source = root / "pond_test.jpg"
            write_test_image(source)
            model = FakeModel(
                image_detections=[(8, 8, 40, 40, 0.91, None)],
            )
            with patch("app.engine.load_yolo", return_value=model):
                result = process_image(
                    source,
                    settings=make_settings(root),
                    output_root=root / "outputs",
                    scene_override="pond",
                )

            self.assertEqual(result.kind, "image")
            self.assertEqual(result.scene, "pond")
            self.assertEqual(result.count, 1)
            self.assertIn("保守估计", result.scene_notice)
            self.assertEqual(result.artifacts["summary_json"], result.output_dir / "detections.json")
            self.assertEqual(result.artifacts["counts_csv"], result.output_dir / "detections.csv")
            self.assertTrue(result.artifacts["annotated"].is_file())
            payload = json.loads(result.artifacts["summary_json"].read_text(encoding="utf-8"))
            self.assertEqual(payload["kind"], "image")
            self.assertEqual(payload["count"], 1)

    def test_process_image_removes_output_directory_when_detection_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source = root / "pond_test.jpg"
            write_test_image(source)
            output_root = root / "outputs"
            model = FakeModel(fail_method="predict")

            with patch("app.engine.load_yolo", return_value=model):
                with self.assertRaisesRegex(RuntimeError, "模拟检测失败"):
                    process_image(
                        source,
                        settings=make_settings(root),
                        output_root=output_root,
                    )

            self.assertTrue(output_root.is_dir())
            self.assertEqual(list(output_root.iterdir()), [])

    def test_process_video_writes_artifacts_and_count_curve(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source = root / "pond_test.avi"
            write_test_video(source)
            tracked_box = (8, 8, 48, 48, 0.88, 1)
            model = FakeModel(frame_detections=[[tracked_box]] * 4)

            with patch("app.engine.load_yolo", return_value=model):
                result = process_video(
                    source,
                    settings=make_settings(root, min_track_seconds=0.5),
                    output_root=root / "outputs",
                    scene_override="pond",
                )

            self.assertEqual(result.kind, "video")
            self.assertEqual(result.frame_count, 4)
            self.assertEqual(result.raw_unique_tracks, 1)
            self.assertEqual(result.stable_unique_tracks, 1)
            self.assertEqual(result.count, 1)
            expected_artifacts = (
                "annotated",
                "counts_csv",
                "tracks_csv",
                "summary_json",
                "count_curve",
                "preview_image",
            )
            for artifact_name in expected_artifacts:
                with self.subTest(artifact=artifact_name):
                    self.assertTrue(result.artifacts[artifact_name].is_file())
            self.assertTrue((result.output_dir / "effective_tracker.yaml").is_file())
            self.assertGreater(result.artifacts["count_curve"].stat().st_size, 0)

    def test_process_video_uses_shared_core_and_canonical_summary(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source = root / "pond_peak_and_last.avi"
            write_test_video(source, frame_count=4, fps=2.0)
            first_id = (8, 8, 40, 40, 0.91, 1)
            second_id = (42, 8, 74, 40, 0.87, 2)
            model = FakeModel(
                frame_detections=[
                    [first_id, second_id],
                    [first_id],
                    [first_id],
                    [],
                ]
            )

            with (
                patch("app.engine.load_yolo", return_value=model),
                patch(
                    "app.engine.tc.process_video_core",
                    wraps=track_count_module.process_video_core,
                ) as process_core,
            ):
                result = process_video(
                    source,
                    settings=make_settings(root, min_track_seconds=0.5),
                    output_root=root / "outputs",
                    scene_override="pond",
                )

            process_core.assert_called_once()
            self.assertEqual(result.count, 2)
            self.assertEqual(result.peak_stable_count, 2)
            self.assertEqual(result.last_stable_count, 0)
            payload = json.loads(
                result.artifacts["summary_json"].read_text(encoding="utf-8")
            )
            self.assertEqual(payload["schema_version"], 2)
            self.assertEqual(payload["source"], str(source.resolve()))
            self.assertNotIn("path", payload["video"])
            self.assertNotIn("tracker", payload["model"])
            self.assertEqual(payload["counts"]["raw_unique_tracks"], 2)
            self.assertEqual(payload["counts"]["stable_unique_tracks"], 2)
            self.assertEqual(payload["counts"]["reported_metric"], "peak_stable_count")
            self.assertEqual(payload["counts"]["reported_count"], 2)
            self.assertEqual(payload["counts"]["peak_stable_count"], 2)
            self.assertEqual(payload["counts"]["last_stable_count"], 0)
            self.assertFalse(payload["count_semantics"]["is_unique_fish_census"])
            self.assertEqual(
                payload["track_fragmentation"]["stable_tracks_per_peak_visible"],
                1.0,
            )
            self.assertEqual(
                payload["review_metrics"]["status"],
                "requires_manual_review",
            )

    def test_process_image_cancellation_cleans_output_directory(self) -> None:
        try:
            from app.engine import ProcessingCancelled
        except ImportError:
            self.fail("ProcessingCancelled is not implemented")
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source = root / "pond_test.jpg"
            write_test_image(source)
            output_root = root / "outputs"

            with patch("app.engine.load_yolo") as load_yolo:
                with self.assertRaises(ProcessingCancelled):
                    process_image(
                        source,
                        settings=make_settings(root),
                        output_root=output_root,
                        cancel_check=lambda: True,
                    )

            load_yolo.assert_not_called()
            self.assertTrue(output_root.is_dir())
            self.assertEqual(list(output_root.iterdir()), [])

    def test_process_video_cancellation_mid_stream_cleans_output_directory(self) -> None:
        try:
            from app.engine import ProcessingCancelled
        except ImportError:
            self.fail("ProcessingCancelled is not implemented")
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source = root / "pond_test.avi"
            write_test_video(source)
            output_root = root / "outputs"
            state = {"track_calls": 0}

            class CancellingModel(FakeModel):
                def track(self, frame, **kwargs):
                    state["track_calls"] += 1
                    return super().track(frame, **kwargs)

            tracked_box = (8, 8, 48, 48, 0.88, 1)
            model = CancellingModel(frame_detections=[[tracked_box]] * 4)
            with patch("app.engine.load_yolo", return_value=model):
                with self.assertRaises(ProcessingCancelled):
                    process_video(
                        source,
                        settings=make_settings(root, min_track_seconds=0.5),
                        output_root=output_root,
                        cancel_check=lambda: state["track_calls"] >= 2,
                    )

            self.assertEqual(state["track_calls"], 2)
            self.assertTrue(output_root.is_dir())
            self.assertEqual(list(output_root.iterdir()), [])


class PrototypeGuiSmokeTests(unittest.TestCase):
    def test_select_multiple_images_and_reject_more_than_twenty(self) -> None:
        window = MainWindow()
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            images = [root / f"pond_{index:02d}.jpg" for index in range(21)]
            for image_path in images:
                write_test_image(image_path)

            with (
                patch(
                    "app.gui.QFileDialog.getOpenFileNames",
                    return_value=([str(path) for path in images[:20]], ""),
                ),
                patch("app.gui.QFileDialog.getOpenFileName", return_value=("", "")),
            ):
                window._select_file("image")

            selected = getattr(window, "source_paths", [])
            self.assertEqual(selected, images[:20])
            self.assertIn("20 张图片", window.file_label.text())
            self.assertTrue(window.btn_start.isEnabled())

            errors: list[str] = []
            with (
                patch(
                    "app.gui.QFileDialog.getOpenFileNames",
                    return_value=([str(path) for path in images], ""),
                ),
                patch("app.gui.QFileDialog.getOpenFileName", return_value=("", "")),
                patch.object(window, "_show_error", side_effect=errors.append),
            ):
                window._select_file("image")

            self.assertEqual(len(window.source_paths), 20)
            self.assertEqual(len(errors), 1)
            self.assertIn("20", errors[0])
        window.close()

    def test_select_multiple_videos_and_reject_more_than_five(self) -> None:
        window = MainWindow()
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            videos = [root / f"pond_{index:02d}.avi" for index in range(6)]
            for video_path in videos:
                write_test_video(video_path, frame_count=2)

            with (
                patch(
                    "app.gui.QFileDialog.getOpenFileNames",
                    return_value=([str(path) for path in videos[:5]], ""),
                ),
                patch("app.gui.QFileDialog.getOpenFileName", return_value=("", "")),
            ):
                window._select_file("video")

            selected = getattr(window, "source_paths", [])
            self.assertEqual(selected, videos[:5])
            self.assertIn("5 份视频", window.file_label.text())

            errors: list[str] = []
            with (
                patch(
                    "app.gui.QFileDialog.getOpenFileNames",
                    return_value=([str(path) for path in videos], ""),
                ),
                patch("app.gui.QFileDialog.getOpenFileName", return_value=("", "")),
                patch.object(window, "_show_error", side_effect=errors.append),
            ):
                window._select_file("video")

            self.assertEqual(len(window.source_paths), 5)
            self.assertEqual(len(errors), 1)
            self.assertIn("5", errors[0])
        window.close()

    def test_output_directory_defaults_to_project_relative_path_and_can_be_customized(self) -> None:
        window = MainWindow()
        self.assertTrue(hasattr(window, "output_dir_edit"))
        self.assertEqual(window.output_dir_edit.text(), "runs/gui")
        self.assertEqual(
            window._configured_output_root(),
            (PROJECT_ROOT / "runs" / "gui").resolve(),
        )

        with tempfile.TemporaryDirectory() as temporary_dir:
            custom_directory = Path(temporary_dir).resolve()
            with patch(
                "app.gui.QFileDialog.getExistingDirectory",
                return_value=str(custom_directory),
            ):
                window._choose_output_dir()
            self.assertEqual(window.output_dir_edit.text(), str(custom_directory))
            self.assertEqual(window._configured_output_root(), custom_directory)

        window.output_dir_edit.setText("custom/outputs")
        self.assertEqual(
            window._configured_output_root(),
            (PROJECT_ROOT / "custom" / "outputs").resolve(),
        )
        window.close()

    def test_batch_worker_processes_each_source_and_collects_failures(self) -> None:
        worker_class = getattr(gui_module, "BatchProcessingWorker", None)
        self.assertIsNotNone(worker_class, "BatchProcessingWorker is not implemented")
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            sources = [root / f"pond_{index}.jpg" for index in range(3)]
            for source in sources:
                write_test_image(source)
            output_root = root / "custom_output"
            calls: list[tuple[Path, object]] = []

            def fake_process_media(source, **kwargs):
                source_path = Path(source)
                calls.append((source_path, kwargs["output_root"]))
                if source_path.name == "pond_1.jpg":
                    raise RuntimeError("模拟单个文件失败")
                return ProcessingResult(
                    kind="image",
                    source=source_path,
                    output_dir=Path(kwargs["output_root"]) / source_path.stem,
                    scene="pond",
                    scene_notice=scene_notice("pond"),
                    count=1,
                    elapsed_seconds=0.1,
                    fps=10.0,
                    frame_count=1,
                )

            worker = worker_class(
                sources,
                "auto",
                output_root,
                ProcessingSettings(),
            )
            completed: list[ProcessingResult] = []
            finished: list[dict[str, object]] = []
            worker.item_completed.connect(lambda result: completed.append(result))
            worker.batch_finished.connect(lambda payload: finished.append(payload))
            with patch("app.gui.process_media", side_effect=fake_process_media):
                worker.run()

            self.assertEqual([call[0] for call in calls], sources)
            self.assertTrue(all(call[1] == output_root for call in calls))
            self.assertEqual(len(completed), 2)
            self.assertEqual(len(finished), 1)
            self.assertEqual(len(finished[0]["results"]), 2)
            self.assertEqual(len(finished[0]["errors"]), 1)
            self.assertEqual(finished[0]["output_root"], output_root)

    def test_batch_worker_cancellation_preserves_completed_and_skips_remaining(self) -> None:
        worker_class = getattr(gui_module, "BatchProcessingWorker", None)
        self.assertIsNotNone(worker_class, "BatchProcessingWorker is not implemented")

        class ControllableBatchWorker(worker_class):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self._test_interrupted = False

            def requestInterruption(self) -> None:
                self._test_interrupted = True

            def isInterruptionRequested(self) -> bool:
                return self._test_interrupted

        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            sources = [root / f"pond_{index}.jpg" for index in range(3)]
            for source in sources:
                write_test_image(source)
            calls: list[Path] = []

            def fake_process_media(source, **kwargs):
                source_path = Path(source)
                calls.append(source_path)
                self.assertTrue(callable(kwargs.get("cancel_check")))
                return ProcessingResult(
                    kind="image",
                    source=source_path,
                    output_dir=root / "out" / source_path.stem,
                    scene="pond",
                    scene_notice=scene_notice("pond"),
                    count=1,
                    elapsed_seconds=0.1,
                    fps=10.0,
                    frame_count=1,
                )

            worker = ControllableBatchWorker(
                sources,
                "auto",
                root / "out",
                ProcessingSettings(),
            )
            completed: list[ProcessingResult] = []
            finished: list[dict[str, object]] = []
            worker.item_completed.connect(
                lambda result: (completed.append(result), worker.requestInterruption())
            )
            worker.batch_finished.connect(lambda payload: finished.append(payload))
            with patch("app.gui.process_media", side_effect=fake_process_media):
                worker.run()

            self.assertEqual(calls, [sources[0]])
            self.assertEqual(len(completed), 1)
            self.assertEqual(len(finished), 1)
            self.assertEqual(len(finished[0]["results"]), 1)
            self.assertEqual(finished[0]["errors"], [])
            self.assertTrue(finished[0]["cancelled"])

    def test_cancel_button_and_cancelled_batch_restore_controls_without_error_dialog(self) -> None:
        window = MainWindow()
        self.assertTrue(hasattr(window, "btn_cancel"))
        self.assertFalse(window.btn_cancel.isEnabled())
        self.assertTrue(hasattr(window, "_cancel_processing"))

        class FakeRunningWorker:
            def __init__(self) -> None:
                self.interruption_requested = False

            def isRunning(self) -> bool:
                return True

            def requestInterruption(self) -> None:
                self.interruption_requested = True

        fake_worker = FakeRunningWorker()
        window.worker = fake_worker
        window._set_busy(True)
        self.assertTrue(window.btn_cancel.isEnabled())
        window._cancel_processing()
        self.assertTrue(fake_worker.interruption_requested)
        self.assertFalse(window.btn_cancel.isEnabled())
        self.assertIn("取消", window.status_label.text())

        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source = root / "pond.jpg"
            write_test_image(source)
            window._set_sources([source], "image")
            result = ProcessingResult(
                kind="image",
                source=source,
                output_dir=root / "out" / "first",
                scene="pond",
                scene_notice=scene_notice("pond"),
                count=1,
                elapsed_seconds=0.1,
                fps=10.0,
                frame_count=1,
            )
            errors: list[str] = []
            with patch.object(window, "_show_error", side_effect=errors.append):
                window._on_batch_finished(
                    {
                        "results": [result],
                        "errors": [],
                        "output_root": root / "out",
                        "cancelled": True,
                    }
                )

            self.assertEqual(errors, [])
            self.assertIn("已取消", window.status_label.text())
            self.assertFalse(window.btn_cancel.isEnabled())
            self.assertTrue(window.btn_start.isEnabled())
            self.assertTrue(window.btn_image.isEnabled())
            self.assertTrue(window.btn_open_dir.isEnabled())
            window.worker = None
        window.close()

    def test_disabled_buttons_render_differently_from_enabled_buttons(self) -> None:
        window = MainWindow()
        window.show()
        APP.processEvents()

        for label, button in (
            ("primary", window.btn_start),
            ("secondary", window.btn_image),
        ):
            with self.subTest(button=label):
                button.setEnabled(True)
                APP.processEvents()
                enabled_image = button.grab().toImage()
                button.setEnabled(False)
                APP.processEvents()
                disabled_image = button.grab().toImage()
                different_pixels = 0
                for y in range(enabled_image.height()):
                    for x in range(enabled_image.width()):
                        if enabled_image.pixel(x, y) != disabled_image.pixel(x, y):
                            different_pixels += 1
                self.assertGreater(different_pixels, 100)
        window.close()

    def test_batch_completion_updates_results_and_reports_partial_failure(self) -> None:
        window = MainWindow()
        self.assertTrue(hasattr(window, "_on_batch_finished"))
        self.assertTrue(hasattr(window, "_set_sources"))
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            sources = [root / f"pond_{index}.jpg" for index in range(3)]
            for source in sources:
                write_test_image(source)
            window._set_sources(sources, "image")
            window._set_busy(True)
            results = [
                ProcessingResult(
                    kind="image",
                    source=sources[0],
                    output_dir=root / "out" / "first",
                    scene="pond",
                    scene_notice=scene_notice("pond"),
                    count=2,
                    elapsed_seconds=0.1,
                    fps=10.0,
                    frame_count=1,
                ),
                ProcessingResult(
                    kind="image",
                    source=sources[2],
                    output_dir=root / "out" / "third",
                    scene="pond",
                    scene_notice=scene_notice("pond"),
                    count=1,
                    elapsed_seconds=0.1,
                    fps=10.0,
                    frame_count=1,
                ),
            ]
            errors: list[str] = []
            with patch.object(window, "_show_error", side_effect=errors.append):
                window._on_batch_finished(
                    {
                        "results": results,
                        "errors": [{"source": str(sources[1]), "error": "损坏文件"}],
                        "output_root": root / "out",
                    }
                )

            self.assertEqual(window.results, results)
            self.assertEqual(window.current_result, results[-1])
            self.assertEqual(window.progress_bar.value(), 100)
            self.assertIn("成功 2", window.status_label.text())
            self.assertIn("失败 1", window.status_label.text())
            self.assertTrue(window.btn_start.isEnabled())
            self.assertTrue(window.btn_image.isEnabled())
            self.assertTrue(window.btn_open_dir.isEnabled())
            self.assertEqual(len(errors), 1)
            self.assertIn("损坏文件", errors[0])
        window.close()

    def test_minimum_window_size_keeps_sidebar_and_workspace_layouts_uncompressed(self) -> None:
        window = MainWindow()
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            sources = [root / f"pond_{index}.jpg" for index in range(3)]
            for source in sources:
                write_test_image(source)
            window._set_sources(sources, "image")
        window.resize(window.minimumSize())
        window.show()
        APP.processEvents()

        sidebar = window.findChild(QFrame, "sidebar")
        workspace = window.findChild(QFrame, "workspace")
        self.assertIsNotNone(sidebar)
        self.assertIsNotNone(workspace)
        self.assertGreaterEqual(sidebar.height(), sidebar.layout().minimumSize().height())
        self.assertGreaterEqual(workspace.height(), workspace.layout().minimumSize().height())

        self.assertLess(
            window.btn_export_json.geometry().bottom(),
            window.btn_export_tracks.geometry().top(),
        )
        self.assertLess(
            window.btn_export_counts.geometry().bottom(),
            window.btn_export_curve.geometry().top(),
        )
        self.assertLess(
            max(
                window.btn_export_tracks.geometry().bottom(),
                window.btn_export_curve.geometry().bottom(),
            ),
            window.btn_open_dir.geometry().top(),
        )
        self.assertLess(
            window.preview_label.geometry().bottom(),
            min(card.geometry().top() for card in window.stat_cards.values()),
        )
        window.close()
        APP.processEvents()

    def test_scene_combo_uses_visible_text_colors_under_dark_system_palette(self) -> None:
        original_palette = APP.palette()
        dark_palette = QPalette()
        dark_palette.setColor(QPalette.ColorRole.Window, QColor("#202020"))
        dark_palette.setColor(QPalette.ColorRole.WindowText, QColor("#ffffff"))
        dark_palette.setColor(QPalette.ColorRole.Base, QColor("#1b1b1b"))
        dark_palette.setColor(QPalette.ColorRole.Text, QColor("#ffffff"))
        APP.setPalette(dark_palette)
        try:
            window = MainWindow()
            window.scene_combo.setCurrentIndex(1)
            self.assertEqual(window.scene_combo.currentText(), "池塘（保守估计）")
            window.show()
            APP.processEvents()
            image = window.scene_combo.grab().toImage()
            dark_text_pixels = 0
            for y in range(6, image.height() - 6):
                for x in range(8, image.width() - 36):
                    color = image.pixelColor(x, y)
                    luminance = (
                        color.red() * 299 + color.green() * 587 + color.blue() * 114
                    ) // 1000
                    if luminance < 160:
                        dark_text_pixels += 1
            self.assertGreater(dark_text_pixels, 50)
            window.close()
        finally:
            APP.setPalette(original_palette)

    def test_count_curve_export_is_enabled_only_for_video_results(self) -> None:
        window = MainWindow()
        image_result = ProcessingResult(
            kind="image",
            source=Path("pond.jpg"),
            output_dir=Path(tempfile.gettempdir()) / "pond_image_result",
            scene="pond",
            scene_notice=scene_notice("pond"),
            count=2,
            elapsed_seconds=0.1,
            fps=10.0,
            frame_count=1,
        )
        window._on_completed(image_result)
        self.assertFalse(window.btn_export_tracks.isEnabled())
        self.assertFalse(window.btn_export_curve.isEnabled())
        self.assertTrue(window.btn_export_json.isEnabled())

        video_result = ProcessingResult(
            kind="video",
            source=Path("pond.mp4"),
            output_dir=Path(tempfile.gettempdir()) / "pond_video_result",
            scene="pond",
            scene_notice=scene_notice("pond"),
            count=1,
            elapsed_seconds=0.2,
            fps=5.0,
            frame_count=4,
            raw_unique_tracks=2,
            stable_unique_tracks=1,
            peak_stable_count=1,
        )
        window._on_completed(video_result)
        self.assertTrue(window.btn_export_tracks.isEnabled())
        self.assertTrue(window.btn_export_curve.isEnabled())
        window.close()

    def test_video_count_card_labels_peak_and_last_frame_separately(self) -> None:
        window = MainWindow()
        video_result = ProcessingResult(
            kind="video",
            source=Path("pond.mp4"),
            output_dir=Path(tempfile.gettempdir()) / "pond_video_result",
            scene="pond",
            scene_notice=scene_notice("pond"),
            count=2,
            elapsed_seconds=0.2,
            fps=5.0,
            frame_count=4,
            raw_unique_tracks=3,
            stable_unique_tracks=3,
            peak_stable_count=2,
            mean_stable_count=1.0,
            last_stable_count=0,
        )

        window._apply_result_display(video_result)

        self.assertEqual(window.stat_cards["count"].title_label.text(), "峰值稳定数量")
        self.assertEqual(window.stat_cards["count"].value_label.text(), "2")
        self.assertEqual(window.stat_cards["peak"].title_label.text(), "末帧稳定")
        self.assertEqual(window.stat_cards["peak"].value_label.text(), "0")
        window.close()

    def test_main_window_initial_state_and_source_selection(self) -> None:
        window = MainWindow()
        self.assertIn("原型", window.windowTitle())
        self.assertEqual(window.scene_combo.count(), 4)
        self.assertIn("保守估计", window.notice_label.text())
        self.assertFalse(window.btn_start.isEnabled())
        self.assertTrue(all(not button.isEnabled() for button in window.export_buttons))

        with tempfile.TemporaryDirectory() as temporary_dir:
            image_path = Path(temporary_dir) / "pond_test.jpg"
            write_test_image(image_path)
            window._set_source(image_path, "image")
            self.assertTrue(window.btn_start.isEnabled())
            self.assertIn("pond_test.jpg", window.file_label.text())
            self.assertIn("保守估计", window.notice_label.text())
            window._clear()
            self.assertFalse(window.btn_start.isEnabled())

        window.close()

    def test_export_json_copies_image_detections_file(self) -> None:
        window = MainWindow()
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source_json = root / "detections.json"
            source_json.write_text('{"kind": "image", "count": 2}\n', encoding="utf-8")
            destination = root / "exported.json"
            window.current_result = ProcessingResult(
                kind="image",
                source=root / "pond.jpg",
                output_dir=root,
                scene="pond",
                scene_notice=scene_notice("pond"),
                count=2,
                elapsed_seconds=0.1,
                fps=10.0,
                frame_count=1,
                artifacts={"summary_json": source_json},
            )
            with patch(
                "app.gui.QFileDialog.getSaveFileName",
                return_value=(str(destination), "JSON 文件 (*.json)"),
            ):
                window._export_artifact("json")

            self.assertEqual(destination.read_bytes(), source_json.read_bytes())
            self.assertIn(str(destination), window.status_label.text())
        window.close()

    def test_export_count_curve_copies_video_png(self) -> None:
        window = MainWindow()
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source_curve = root / "count_curve.png"
            write_test_image(source_curve)
            destination = root / "exported_curve.png"
            window.current_result = ProcessingResult(
                kind="video",
                source=root / "pond.mp4",
                output_dir=root,
                scene="pond",
                scene_notice=scene_notice("pond"),
                count=1,
                elapsed_seconds=0.1,
                fps=10.0,
                frame_count=4,
                artifacts={"count_curve": source_curve},
            )
            with patch(
                "app.gui.QFileDialog.getSaveFileName",
                return_value=(str(destination), "PNG 图片 (*.png)"),
            ):
                window._export_artifact("count_curve")

            self.assertEqual(destination.read_bytes(), source_curve.read_bytes())
            self.assertIn(str(destination), window.status_label.text())
        window.close()

    def test_processing_worker_failure_signal_restores_window_controls(self) -> None:
        window = MainWindow()
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source = root / "pond_test.jpg"
            write_test_image(source)
            window._set_source(source, "image")
            window._set_busy(True)
            self.assertTrue(all(not button.isEnabled() for button in window.export_buttons))

            worker = ProcessingWorker(
                source,
                "auto",
                root / "outputs",
                window.settings,
                window,
            )
            worker.failed.connect(window._on_failed)
            errors: list[str] = []
            with (
                patch("app.gui.process_media", side_effect=RuntimeError("模拟处理失败")),
                patch.object(window, "_show_error", side_effect=errors.append),
            ):
                worker.run()

            self.assertEqual(errors, ["模拟处理失败"])
            self.assertIn("处理失败", window.status_label.text())
            self.assertEqual(window.progress_bar.value(), 0)
            self.assertTrue(window.btn_image.isEnabled())
            self.assertTrue(window.btn_video.isEnabled())
            self.assertTrue(window.btn_clear.isEnabled())
            self.assertTrue(window.btn_start.isEnabled())
            self.assertTrue(window.scene_combo.isEnabled())
            self.assertTrue(all(not button.isEnabled() for button in window.export_buttons))
        window.close()


if __name__ == "__main__":
    unittest.main()
