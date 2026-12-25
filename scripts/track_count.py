from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = PROJECT_ROOT / "models" / "best.pt"
DEFAULT_TRACKER = PROJECT_ROOT / "config" / "bytetrack_fish.yaml"
ProgressCallback = Callable[[int, np.ndarray | None, str], None]
CancelCheck = Callable[[], bool]
FrameAnnotator = Callable[[np.ndarray, int], np.ndarray]
ModelLoader = Callable[[Path], object]


class VideoProcessingCancelled(RuntimeError):
    """Raised when a video processing task is cancelled."""


class VideoProcessingOutcome:
    def __init__(
        self,
        *,
        output_dir: Path,
        summary: dict[str, object],
        summary_path: Path,
        frame_count: int,
        reported_count: int,
        raw_unique_tracks: int,
        stable_unique_tracks: int,
        peak_stable_count: int,
        last_stable_count: int,
        mean_stable_count: float,
        median_stable_count: float,
        actual_video_codec: str,
        elapsed_seconds: float,
        fps: float,
        artifacts: dict[str, Path],
    ) -> None:
        self.output_dir = output_dir
        self.summary = summary
        self.summary_path = summary_path
        self.frame_count = frame_count
        self.reported_count = reported_count
        self.raw_unique_tracks = raw_unique_tracks
        self.stable_unique_tracks = stable_unique_tracks
        self.peak_stable_count = peak_stable_count
        self.last_stable_count = last_stable_count
        self.mean_stable_count = mean_stable_count
        self.median_stable_count = median_stable_count
        self.actual_video_codec = actual_video_codec
        self.elapsed_seconds = elapsed_seconds
        self.fps = fps
        self.artifacts = artifacts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Track fish with ByteTrack and export counts and annotated video."
    )
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--source", required=True)
    parser.add_argument("--tracker", default=str(DEFAULT_TRACKER))
    parser.add_argument("--name", required=True)
    parser.add_argument("--output-root", default="runs/count")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--device", default="0")
    parser.add_argument("--min-track-seconds", type=float, default=1.0)
    parser.add_argument("--video-codec", default="avc1")
    parser.add_argument(
        "--sample-times",
        default="",
        help="Comma-separated timestamps in seconds for extracted count frames.",
    )
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--progress-interval", type=int, default=30)
    return parser.parse_args()


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_image_safely(path: Path, image: np.ndarray) -> None:
    success, encoded = cv2.imencode(path.suffix, image)
    if not success:
        raise RuntimeError(f"Unable to encode image: {path}")
    encoded.tofile(path)


def validate_codec(codec: str) -> None:
    if len(codec) != 4:
        raise ValueError("video codec must contain exactly four characters")
    try:
        codec.encode("ascii")
    except UnicodeEncodeError as error:
        raise ValueError("video codec must contain ASCII characters only") from error


def open_video_writer(
    path: Path,
    fps: float,
    size: tuple[int, int],
    preferred_codec: str,
) -> tuple[cv2.VideoWriter, str]:
    validate_codec(preferred_codec)
    codecs = [preferred_codec]
    recognized = {value.lower() for value in codecs}
    if "h264" not in recognized:
        codecs.append("H264")
        recognized.add("h264")
    if "mp4v" not in recognized:
        codecs.append("mp4v")
    for codec in codecs:
        validate_codec(codec)
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*codec),
            fps,
            size,
        )
        if writer.isOpened():
            return writer, codec
        writer.release()
    raise RuntimeError(f"Unable to open video writer: {path}")


def validate_name(name: str) -> None:
    if not name or any(
        character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
        for character in name
    ):
        raise ValueError("Run name may contain only letters, numbers, dot, dash and underscore")


def parse_sample_times(value: str) -> list[float]:
    if not value.strip():
        return []
    try:
        times = [float(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise ValueError("sample times must be comma-separated numbers") from error
    if any(value < 0 for value in times):
        raise ValueError("sample times cannot be negative")
    return sorted(set(times))


def validate_tracker(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Tracker config not found: {path}")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("tracker_type") != "bytetrack":
        raise ValueError("Tracker config must use tracker_type: bytetrack")
    return config


def resolve_tracker_thresholds(
    tracker_config: dict[str, object],
    confidence_threshold: float,
) -> tuple[float, dict[str, object]]:
    try:
        low = float(tracker_config.get("track_low_thresh", 0.1))
        high = float(tracker_config.get("track_high_thresh", confidence_threshold))
        new_track = float(tracker_config.get("new_track_thresh", high))
    except (TypeError, ValueError) as error:
        raise ValueError("Tracker thresholds must be numeric") from error
    if not (0.0 < low < high <= 1.0):
        raise ValueError(
            "Tracker thresholds must satisfy 0 < track_low_thresh < "
            "track_high_thresh <= 1"
        )
    if not (0.0 < confidence_threshold <= 1.0):
        raise ValueError("confidence threshold must be in (0, 1]")
    if confidence_threshold < low:
        raise ValueError(
            "conf must be at least tracker track_low_thresh so low-score "
            "associations can reach ByteTrack"
        )

    # Feed low-score boxes to ByteTrack, which keeps scores >= high as the
    # first association stage and scores in [low, high) for the second stage.
    # Otherwise the detector's conf filter would discard the low stage before
    # the tracker ever sees it.
    detector_conf = min(confidence_threshold, low)
    effective_config = dict(tracker_config)
    effective_config["track_low_thresh"] = low
    effective_config["track_high_thresh"] = confidence_threshold
    effective_config["new_track_thresh"] = min(new_track, confidence_threshold)
    return detector_conf, effective_config


def open_video(path: Path) -> tuple[cv2.VideoCapture, dict[str, float | int]]:
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Unable to open video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise ValueError(f"Invalid video metadata: {path}")
    return capture, {
        "fps": fps,
        "width": width,
        "height": height,
        "frame_count": frame_count,
        "duration_seconds": frame_count / fps if frame_count > 0 else 0.0,
    }


def box_records(result) -> list[dict[str, object]]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    coordinates = boxes.xyxy.cpu().tolist()
    confidences = boxes.conf.cpu().tolist()
    track_ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(boxes)
    classes = boxes.cls.int().cpu().tolist()
    return [
        {
            "track_id": track_id,
            "bbox": [float(value) for value in box],
            "confidence": float(confidence),
            "class_id": int(class_id),
        }
        for box, confidence, track_id, class_id in zip(
            coordinates,
            confidences,
            track_ids,
            classes,
            strict=True,
        )
    ]


def compute_track_stats(
    frame_records: list[dict[str, object]],
    fps: float,
) -> dict[int, dict[str, float | int]]:
    tracks: dict[int, dict[str, float | int]] = {}
    for frame_record in frame_records:
        frame_index = int(frame_record["frame_index"])
        for box in frame_record["boxes"]:
            track_id = box["track_id"]
            if track_id is None:
                continue
            track_id = int(track_id)
            x1, y1, x2, y2 = box["bbox"]
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            confidence = float(box["confidence"])
            record = tracks.get(track_id)
            if record is None:
                record = {
                    "track_id": track_id,
                    "first_frame": frame_index,
                    "last_frame": frame_index,
                    "observed_frames": 0,
                    "confidence_sum": 0.0,
                    "max_confidence": confidence,
                    "start_x": center_x,
                    "start_y": center_y,
                    "end_x": center_x,
                    "end_y": center_y,
                }
                tracks[track_id] = record
            record["last_frame"] = frame_index
            record["observed_frames"] = int(record["observed_frames"]) + 1
            record["confidence_sum"] = float(record["confidence_sum"]) + confidence
            record["max_confidence"] = max(float(record["max_confidence"]), confidence)
            record["end_x"] = center_x
            record["end_y"] = center_y
    for record in tracks.values():
        observed_frames = int(record["observed_frames"])
        record["mean_confidence"] = float(record["confidence_sum"]) / observed_frames
        record["duration_seconds"] = observed_frames / fps
    return tracks


def apply_stable_filter(
    frame_records: list[dict[str, object]],
    tracks: dict[int, dict[str, float | int]],
    min_track_frames: int,
) -> set[int]:
    stable_ids = {
        track_id
        for track_id, record in tracks.items()
        if int(record["observed_frames"]) >= min_track_frames
    }
    for frame_record in frame_records:
        active_ids = {
            int(box["track_id"])
            for box in frame_record["boxes"]
            if box["track_id"] is not None
        }
        frame_record["raw_track_ids"] = sorted(active_ids)
        frame_record["stable_track_ids"] = sorted(active_ids & stable_ids)
        frame_record["raw_track_count"] = len(active_ids)
        frame_record["stable_count"] = len(active_ids & stable_ids)
        frame_record["unassigned_detections"] = sum(
            1 for box in frame_record["boxes"] if box["track_id"] is None
        )
    return stable_ids


def summarize_detection_quality(
    frame_records: list[dict[str, object]],
    width: int,
    height: int,
) -> dict[str, object]:
    frame_area = float(width * height)
    all_confidences: list[float] = []
    all_area_ratios: list[float] = []
    detections_per_frame: list[int] = []
    for frame_record in frame_records:
        boxes = frame_record["boxes"]
        detections_per_frame.append(len(boxes))
        for box in boxes:
            x1, y1, x2, y2 = box["bbox"]
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            all_area_ratios.append(area / frame_area)
            all_confidences.append(float(box["confidence"]))

    frames_with_detections = sum(1 for count in detections_per_frame if count > 0)
    low_confidence_boxes = sum(
        1 for confidence in all_confidences if confidence < 0.25
    )
    large_boxes = sum(1 for area_ratio in all_area_ratios if area_ratio > 0.25)
    quality = {
        "total_boxes": len(all_confidences),
        "frames_with_detections": frames_with_detections,
        "frames_without_detections": len(frame_records) - frames_with_detections,
        "mean_detections_per_frame": statistics.fmean(detections_per_frame),
        "low_confidence_box_ratio": (
            low_confidence_boxes / len(all_confidences) if all_confidences else 0.0
        ),
        "mean_box_area_ratio": (
            statistics.fmean(all_area_ratios) if all_area_ratios else 0.0
        ),
        "median_box_area_ratio": (
            statistics.median(all_area_ratios) if all_area_ratios else 0.0
        ),
        "max_box_area_ratio": max(all_area_ratios, default=0.0),
        "boxes_over_25_percent_frame_ratio": (
            large_boxes / len(all_area_ratios) if all_area_ratios else 0.0
        ),
    }
    flags: list[str] = []
    if frames_with_detections / len(frame_records) < 0.5:
        flags.append("sparse_detection")
    if float(quality["median_box_area_ratio"]) > 0.05:
        flags.append("large_median_box")
    if float(quality["boxes_over_25_percent_frame_ratio"]) > 0.05:
        flags.append("boxes_over_quarter_frame")
    quality["flags"] = flags
    return quality


def nearest_sample_frames(
    sample_times: list[float],
    fps: float,
    frame_count: int,
) -> list[dict[str, float | int]]:
    samples: list[dict[str, float | int]] = []
    for requested_time in sample_times:
        frame_index = min(round(requested_time * fps), max(frame_count - 1, 0))
        samples.append(
            {
                "requested_time_seconds": requested_time,
                "frame_index": frame_index,
                "actual_time_seconds": frame_index / fps,
            }
        )
    return samples


def write_counts_csv(path: Path, frame_records: list[dict[str, object]], fps: float) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "frame_index",
                "timestamp_seconds",
                "raw_track_count",
                "stable_count",
                "unassigned_detections",
                "raw_track_ids",
                "stable_track_ids",
            ),
        )
        writer.writeheader()
        for record in frame_records:
            writer.writerow(
                {
                    "frame_index": record["frame_index"],
                    "timestamp_seconds": f"{int(record['frame_index']) / fps:.3f}",
                    "raw_track_count": record["raw_track_count"],
                    "stable_count": record["stable_count"],
                    "unassigned_detections": record["unassigned_detections"],
                    "raw_track_ids": " ".join(map(str, record["raw_track_ids"])),
                    "stable_track_ids": " ".join(map(str, record["stable_track_ids"])),
                }
            )


def write_tracks_csv(
    path: Path,
    tracks: dict[int, dict[str, float | int]],
    stable_ids: set[int],
) -> None:
    fieldnames = (
        "track_id",
        "stable",
        "first_frame",
        "last_frame",
        "observed_frames",
        "duration_seconds",
        "mean_confidence",
        "max_confidence",
        "start_x",
        "start_y",
        "end_x",
        "end_y",
    )
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for track_id in sorted(tracks):
            record = dict(tracks[track_id])
            record["stable"] = str(track_id in stable_ids).lower()
            writer.writerow({field: record[field] for field in fieldnames})


def draw_annotated_frame(
    frame,
    boxes: list[dict[str, object]],
    stable_ids: set[int],
    frame_index: int,
    fps: float,
    stable_count: int,
    raw_track_count: int,
    quality_flags: list[str],
):
    annotated = frame.copy()
    for box in boxes:
        x1, y1, x2, y2 = (round(value) for value in box["bbox"])
        track_id = box["track_id"]
        stable = track_id is not None and int(track_id) in stable_ids
        color = (40, 180, 40) if stable else (0, 140, 255)
        label = f"ID {track_id}" if track_id is not None else "unassigned"
        label += f" {float(box['confidence']):.2f}"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        text_width, text_height = text_size
        text_y = max(y1, text_height + 5)
        cv2.rectangle(
            annotated,
            (x1, text_y - text_height - 5),
            (x1 + text_width + 4, text_y),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 2, text_y - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    overlay = (
        f"t={frame_index / fps:05.2f}s | IDs={raw_track_count} | stable={stable_count}"
    )
    overlay_height = 72 if quality_flags else 42
    cv2.rectangle(annotated, (8, 8), (520, overlay_height), (0, 0, 0), -1)
    cv2.putText(
        annotated,
        overlay,
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    if quality_flags:
        warning = "REVIEW: automatic detection quality check failed"
        cv2.putText(
            annotated,
            warning,
            (16, 64),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 180, 255),
            2,
            cv2.LINE_AA,
        )
    return annotated


def create_count_curve(path: Path, frame_records: list[dict[str, object]], fps: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    times = [int(record["frame_index"]) / fps for record in frame_records]
    raw_counts = [int(record["raw_track_count"]) for record in frame_records]
    stable_counts = [int(record["stable_count"]) for record in frame_records]
    figure, axis = plt.subplots(figsize=(10, 4.5))
    axis.plot(times, raw_counts, label="raw tracked IDs", color="#D97706", linewidth=1)
    axis.plot(times, stable_counts, label="stable IDs", color="#15803D", linewidth=1.4)
    axis.set_xlabel("Time (seconds)")
    axis.set_ylabel("Visible count")
    axis.set_title("Tracked fish count over time")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _raise_if_video_cancelled(cancel_check: CancelCheck | None) -> None:
    if cancel_check is not None and cancel_check():
        raise VideoProcessingCancelled("Processing cancelled")


def _notify_progress(
    callback: ProgressCallback | None,
    percent: int,
    image: np.ndarray | None,
    message: str,
) -> None:
    if callback is not None:
        callback(max(0, min(100, int(percent))), image, message)


def _default_model_loader(model_path: Path):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / "config"))
    from ultralytics import YOLO

    return YOLO(str(model_path))


def process_video_core(
    *,
    source: Path,
    model_path: Path,
    tracker_path: Path,
    output_dir: Path,
    imgsz: int = 640,
    confidence_threshold: float = 0.25,
    iou_threshold: float = 0.7,
    min_track_seconds: float = 1.0,
    video_codec: str = "avc1",
    device: str = "0",
    max_frames: int = 0,
    sample_times: list[float] | tuple[float, ...] | None = None,
    scene: str | None = None,
    progress_callback: ProgressCallback | None = None,
    cancel_check: CancelCheck | None = None,
    frame_annotator: FrameAnnotator | None = None,
    preview_image_path: Path | None = None,
    model_loader: ModelLoader | None = None,
    command: list[str] | None = None,
    progress_interval: int = 5,
) -> VideoProcessingOutcome:
    source_path = Path(source).resolve()
    resolved_model_path = Path(model_path).resolve()
    resolved_tracker_path = Path(tracker_path).resolve()
    resolved_output_dir = Path(output_dir).resolve()
    preview_path = (
        Path(preview_image_path).resolve()
        if preview_image_path is not None
        else None
    )

    if not source_path.is_file():
        raise FileNotFoundError(f"Video not found: {source_path}")
    if model_loader is None and not resolved_model_path.is_file():
        raise FileNotFoundError(f"Model weight not found: {resolved_model_path}")
    tracker_config = validate_tracker(resolved_tracker_path)
    detector_conf, effective_tracker_config = resolve_tracker_thresholds(
        tracker_config,
        confidence_threshold,
    )
    validate_codec(video_codec)
    if min_track_seconds <= 0:
        raise ValueError("min-track-seconds must be positive")
    if not 0 < confidence_threshold < 1 or not 0 < iou_threshold < 1:
        raise ValueError("conf and iou must be between 0 and 1")
    if imgsz < 32:
        raise ValueError("imgsz must be at least 32")
    if max_frames < 0:
        raise ValueError("max-frames cannot be negative")
    if progress_interval < 0:
        raise ValueError("progress-interval cannot be negative")

    resolved_output_dir.mkdir(parents=True, exist_ok=True)
    effective_tracker_path = resolved_output_dir / "effective_tracker.yaml"
    effective_tracker_path.write_text(
        yaml.safe_dump(effective_tracker_config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    sample_dir = resolved_output_dir / "samples"
    sample_dir.mkdir(exist_ok=True)

    _raise_if_video_cancelled(cancel_check)
    capture, video_info = open_video(source_path)
    fps = float(video_info["fps"])
    width = int(video_info["width"])
    height = int(video_info["height"])
    source_frame_count = int(video_info["frame_count"])
    if source_frame_count > 0 and max_frames > 0:
        frame_limit = min(source_frame_count, max_frames)
    elif max_frames > 0:
        frame_limit = max_frames
    else:
        frame_limit = source_frame_count
    sample_values = sorted(
        {float(value) for value in (sample_times or [])}
    )
    samples = nearest_sample_frames(
        sample_values,
        fps,
        frame_limit if frame_limit > 0 else max(1, source_frame_count),
    )
    sample_by_frame: dict[int, list[dict[str, object]]] = {}
    for sample in samples:
        sample_by_frame.setdefault(int(sample["frame_index"]), []).append(sample)

    loader = model_loader or _default_model_loader
    model = loader(resolved_model_path)
    frame_records: list[dict[str, object]] = []
    last_preview: np.ndarray | None = None
    tracking_started = time.perf_counter()
    frame_index = 0
    _notify_progress(
        progress_callback,
        5,
        None,
        "正在执行 YOLO + ByteTrack 逐帧跟踪…",
    )
    try:
        while True:
            _raise_if_video_cancelled(cancel_check)
            if frame_limit > 0 and frame_index >= frame_limit:
                break
            success, frame = capture.read()
            if not success:
                break
            result = model.track(
                frame,
                persist=True,
                tracker=str(effective_tracker_path),
                imgsz=imgsz,
                conf=detector_conf,
                iou=iou_threshold,
                device=device,
                verbose=False,
            )[0]
            _raise_if_video_cancelled(cancel_check)
            frame_records.append(
                {
                    "frame_index": frame_index,
                    "boxes": box_records(result),
                }
            )
            last_preview = frame
            should_notify = (
                progress_interval > 0
                and (
                    frame_index == 0
                    or (frame_index + 1) % progress_interval == 0
                )
            )
            if should_notify:
                if frame_limit > 0:
                    percent = 6 + int(
                        54 * min(frame_index + 1, frame_limit) / frame_limit
                    )
                else:
                    percent = min(59, 6 + frame_index // 10)
                _notify_progress(
                    progress_callback,
                    percent,
                    frame,
                    f"正在跟踪：已处理 {frame_index + 1} 帧",
                )
            frame_index += 1
    finally:
        capture.release()
    if not frame_records:
        raise RuntimeError("No frames were processed")
    _raise_if_video_cancelled(cancel_check)
    tracking_elapsed = time.perf_counter() - tracking_started

    min_track_frames = max(1, math.ceil(min_track_seconds * fps))
    tracks = compute_track_stats(frame_records, fps)
    stable_ids = apply_stable_filter(frame_records, tracks, min_track_frames)
    stable_tracks = {track_id: tracks[track_id] for track_id in stable_ids}
    detection_quality = summarize_detection_quality(
        frame_records,
        width,
        height,
    )
    stable_counts = [int(record["stable_count"]) for record in frame_records]
    raw_counts = [int(record["raw_track_count"]) for record in frame_records]
    raw_unique_tracks = len(tracks)
    stable_unique_tracks = len(stable_ids)
    peak_raw_count = max(raw_counts, default=0)
    peak_stable_count = max(stable_counts, default=0)
    last_stable_count = stable_counts[-1] if stable_counts else 0
    mean_stable_count = statistics.fmean(stable_counts)
    median_stable_count = float(statistics.median(stable_counts))
    reported_count = peak_stable_count

    for sample in samples:
        record = frame_records[int(sample["frame_index"])]
        sample["raw_track_count"] = int(record["raw_track_count"])
        sample["stable_count"] = int(record["stable_count"])
        sample["stable_track_ids"] = list(record["stable_track_ids"])
        sample_number = samples.index(sample) + 1
        sample["original_image"] = f"samples/sample_{sample_number}_original.jpg"
        sample["annotated_image"] = f"samples/sample_{sample_number}_annotated.jpg"

    counts_path = resolved_output_dir / "counts.csv"
    tracks_path = resolved_output_dir / "tracks.csv"
    curve_path = resolved_output_dir / "count_curve.png"
    write_counts_csv(counts_path, frame_records, fps)
    write_tracks_csv(tracks_path, tracks, stable_ids)
    create_count_curve(curve_path, frame_records, fps)

    annotated_path = resolved_output_dir / "annotated.mp4"
    writer, actual_codec = open_video_writer(
        annotated_path,
        fps,
        (width, height),
        video_codec,
    )
    capture, _ = open_video(source_path)
    processed_frames = len(frame_records)
    preview_index = min(processed_frames // 2, processed_frames - 1)
    rendered_preview: np.ndarray | None = None
    render_started = time.perf_counter()
    try:
        for frame_index, record in enumerate(frame_records):
            _raise_if_video_cancelled(cancel_check)
            success, frame = capture.read()
            if not success:
                raise RuntimeError("Video ended during annotation rendering")
            annotated = draw_annotated_frame(
                frame,
                record["boxes"],
                stable_ids,
                frame_index,
                fps,
                int(record["stable_count"]),
                int(record["raw_track_count"]),
                list(detection_quality["flags"]),
            )
            if frame_annotator is not None:
                annotated = frame_annotator(annotated, frame_index)
            writer.write(annotated)
            if frame_index == preview_index:
                rendered_preview = annotated.copy()
                if preview_path is not None:
                    preview_path.parent.mkdir(parents=True, exist_ok=True)
                    write_image_safely(preview_path, annotated)
                _notify_progress(
                    progress_callback,
                    85,
                    annotated,
                    "正在生成标注视频…",
                )
            elif progress_interval > 0 and frame_index % max(10, progress_interval) == 0:
                percent = 60 + int(38 * (frame_index + 1) / processed_frames)
                _notify_progress(
                    progress_callback,
                    percent,
                    None,
                    f"正在渲染：{frame_index + 1}/{processed_frames} 帧",
                )
            for sample in sample_by_frame.get(frame_index, []):
                sample_number = samples.index(sample) + 1
                write_image_safely(
                    sample_dir / f"sample_{sample_number}_original.jpg",
                    frame,
                )
                write_image_safely(
                    sample_dir / f"sample_{sample_number}_annotated.jpg",
                    annotated,
                )
    finally:
        capture.release()
        writer.release()
    render_elapsed = time.perf_counter() - render_started
    _raise_if_video_cancelled(cancel_check)

    stable_durations = [
        float(record["duration_seconds"]) for record in stable_tracks.values()
    ]
    total_elapsed = tracking_elapsed + render_elapsed
    summary_path = resolved_output_dir / "summary.json"
    preview_name = preview_path.name if preview_path is not None and preview_path.is_file() else None
    artifacts = {
        "annotated_video": "annotated.mp4",
        "video_codec": actual_codec,
        "counts_csv": "counts.csv",
        "tracks_csv": "tracks.csv",
        "count_curve": "count_curve.png",
        "summary_json": "summary.json",
        "preview_image": preview_name,
        "effective_tracker": "effective_tracker.yaml",
        "samples": "samples",
    }
    summary: dict[str, object] = {
        "schema_version": 2,
        "kind": "video",
        "timestamp": datetime.now().astimezone().isoformat(),
        "command": command,
        "source": str(source_path),
        "scene": scene or "unspecified",
        "video": {
            "fps": fps,
            "width": width,
            "height": height,
            "source_frame_count": source_frame_count,
            "processed_frames": processed_frames,
            "processed_duration_seconds": processed_frames / fps,
        },
        "model": {
            "path": str(resolved_model_path),
            "sha256": sha256_file(resolved_model_path),
            "size_bytes": resolved_model_path.stat().st_size,
        },
        "tracker": {
            "config": str(resolved_tracker_path),
            "effective_config": str(effective_tracker_path),
            "config_values": tracker_config,
            "effective_values": effective_tracker_config,
        },
        "settings": {
            "imgsz": imgsz,
            "confidence_threshold": confidence_threshold,
            "detector_inference_conf": detector_conf,
            "low_confidence_association_enabled": detector_conf < confidence_threshold,
            "iou_threshold": iou_threshold,
            "min_track_seconds": min_track_seconds,
            "min_track_frames": min_track_frames,
            "device": device,
        },
        "counts": {
            "raw_unique_tracks": raw_unique_tracks,
            "stable_unique_tracks": stable_unique_tracks,
            "short_track_count": raw_unique_tracks - stable_unique_tracks,
            "peak_raw_count": peak_raw_count,
            "peak_stable_count": peak_stable_count,
            "last_stable_count": last_stable_count,
            "mean_raw_count": statistics.fmean(raw_counts),
            "mean_stable_count": mean_stable_count,
            "median_stable_count": median_stable_count,
            "reported_metric": "peak_stable_count",
            "reported_count": reported_count,
            "stable_duration_seconds": {
                "min": min(stable_durations) if stable_durations else 0,
                "median": statistics.median(stable_durations)
                if stable_durations
                else 0,
                "max": max(stable_durations) if stable_durations else 0,
            },
        },
        "count_semantics": {
            "reported_metric": "peak_stable_count",
            "definition": (
                "Maximum number of stable track IDs visible in a single frame. "
                "It is a video-level reference value, not a census of unique fish; "
                "entries, exits, missed detections and track fragmentation can change it."
            ),
            "is_unique_fish_census": False,
        },
        "track_fragmentation": {
            "stable_tracks_per_peak_visible": (
                stable_unique_tracks / peak_stable_count
                if peak_stable_count > 0
                else 0.0
            ),
            "raw_tracks_per_peak_visible": (
                raw_unique_tracks / peak_raw_count if peak_raw_count > 0 else 0.0
            ),
            "note": (
                "Values above 1 can reflect fish entering or leaving the frame, "
                "track ID splitting, or both. This is a diagnostic ratio, not an "
                "estimate of the number of ID switches."
            ),
        },
        "detection_quality": detection_quality,
        "timing": {
            "tracking_seconds": tracking_elapsed,
            "rendering_seconds": render_elapsed,
            "total_seconds": total_elapsed,
            "tracking_fps": (
                processed_frames / tracking_elapsed if tracking_elapsed > 0 else 0.0
            ),
            "processing_fps": (
                processed_frames / total_elapsed if total_elapsed > 0 else 0.0
            ),
        },
        "sample_points": samples,
        "review_metrics": {
            "status": "requires_manual_review",
            "mae": None,
            "rmse": None,
            "mean_relative_error_percent": None,
            "obvious_id_switch_count": None,
            "mota": None,
            "motp": None,
            "idf1": None,
            "note": (
                "Populate only from an explicitly defined manual evaluation. "
                "Time-point counts alone do not provide frame-level trajectory "
                "ground truth for MOTA, MOTP or IDF1."
            ),
        },
        "artifacts": artifacts,
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    final_preview = rendered_preview if rendered_preview is not None else last_preview
    _notify_progress(
        progress_callback,
        100,
        final_preview,
        (
            f"处理完成：峰值稳定数量 {reported_count}，"
            f"稳定轨迹 {stable_unique_tracks} 条，末帧稳定 {last_stable_count}。"
        ),
    )
    return VideoProcessingOutcome(
        output_dir=resolved_output_dir,
        summary=summary,
        summary_path=summary_path,
        frame_count=processed_frames,
        reported_count=reported_count,
        raw_unique_tracks=raw_unique_tracks,
        stable_unique_tracks=stable_unique_tracks,
        peak_stable_count=peak_stable_count,
        last_stable_count=last_stable_count,
        mean_stable_count=mean_stable_count,
        median_stable_count=median_stable_count,
        actual_video_codec=actual_codec,
        elapsed_seconds=total_elapsed,
        fps=processed_frames / total_elapsed if total_elapsed > 0 else 0.0,
        artifacts={
            "annotated": annotated_path,
            "counts_csv": counts_path,
            "tracks_csv": tracks_path,
            "summary_json": summary_path,
            "count_curve": curve_path,
            "preview_image": preview_path
            if preview_path is not None and preview_path.is_file()
            else None,
            "effective_tracker": effective_tracker_path,
            "samples": sample_dir,
        },
    )


def process_video(args: argparse.Namespace) -> Path:
    validate_name(args.name)
    validate_codec(args.video_codec)
    if args.min_track_seconds <= 0:
        raise ValueError("min-track-seconds must be positive")
    if not 0 < args.conf < 1 or not 0 < args.iou < 1:
        raise ValueError("conf and iou must be between 0 and 1")
    if args.imgsz < 32:
        raise ValueError("imgsz must be at least 32")
    if args.max_frames < 0:
        raise ValueError("max-frames cannot be negative")
    if args.progress_interval < 0:
        raise ValueError("progress-interval cannot be negative")

    tracker_path = resolve_path(args.tracker)
    validate_tracker(tracker_path)
    source_path = resolve_path(args.source)
    if not source_path.is_file():
        raise FileNotFoundError(f"Video not found: {source_path}")
    model_path = resolve_path(args.model)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model weight not found: {model_path}")

    output_dir = resolve_path(args.output_root) / args.name
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    outcome = process_video_core(
        source=source_path,
        model_path=model_path,
        tracker_path=tracker_path,
        output_dir=output_dir,
        imgsz=args.imgsz,
        confidence_threshold=args.conf,
        iou_threshold=args.iou,
        min_track_seconds=args.min_track_seconds,
        video_codec=args.video_codec,
        device=args.device,
        max_frames=args.max_frames,
        sample_times=parse_sample_times(args.sample_times),
        command=[sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
        progress_interval=args.progress_interval,
    )
    print(f"Counting complete: {outcome.output_dir}")
    return outcome.output_dir


def main() -> int:
    args = parse_args()
    try:
        process_video(args)
    except (
        FileExistsError,
        FileNotFoundError,
        RuntimeError,
        ValueError,
        yaml.YAMLError,
    ) as error:
        print(str(error), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
