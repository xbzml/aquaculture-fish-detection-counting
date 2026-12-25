from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import yaml

from scripts import track_count as tc


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = PROJECT_ROOT / "models" / "best_video_adapted.pt"
DEFAULT_TRACKER = PROJECT_ROOT / "config" / "bytetrack_fish.yaml"
DEFAULT_OUTPUT_DIRECTORY = "runs/gui"
DEFAULT_OUTPUT_ROOT = Path(DEFAULT_OUTPUT_DIRECTORY)
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}
ProgressCallback = Callable[[int, np.ndarray | None, str], None]
CancelCheck = Callable[[], bool]


class ProcessingCancelled(RuntimeError):
    """Raised when the user cancels an active processing task."""


def _raise_if_cancelled(cancel_check: CancelCheck | None) -> None:
    if cancel_check is not None and cancel_check():
        raise ProcessingCancelled("处理已取消")


@dataclass(frozen=True)
class ProcessingSettings:
    model_path: Path = DEFAULT_MODEL
    tracker_path: Path = DEFAULT_TRACKER
    imgsz: int = 640
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.70
    min_track_seconds: float = 1.0
    video_codec: str = "avc1"
    device: str = "auto"
    max_frames: int = 0


@dataclass
class ProcessingResult:
    kind: str
    source: Path
    output_dir: Path
    scene: str
    scene_notice: str
    count: int
    elapsed_seconds: float
    fps: float
    frame_count: int
    artifacts: dict[str, Path] = field(default_factory=dict)
    raw_unique_tracks: int = 0
    stable_unique_tracks: int = 0
    peak_stable_count: int = 0
    mean_stable_count: float = 0.0
    actual_video_codec: str = ""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def resolve_output_root(value: str | Path | None = None) -> Path:
    if value is None or not str(value).strip():
        path = DEFAULT_OUTPUT_ROOT
    else:
        path = Path(str(value).strip().strip('"')).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def classify_source(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    raise ValueError(
        "不支持的文件类型，请选择常见图片（JPG/PNG/BMP/WEBP）或视频（MP4/AVI/MOV/MKV/WEBM）。"
    )


def resolve_scene(source: Path, override: str = "auto") -> str:
    if override in {"pond", "trout", "other"}:
        return override
    name = source.stem.lower()
    if any(token in name for token in ("trout", "rainbow", "虹鳟")):
        return "trout"
    if any(token in name for token in ("pond", "qian", "talapia", "锦鲤", "池塘", "田鱼")):
        return "pond"
    return "other"


def scene_notice(scene: str) -> str:
    if scene == "pond":
        return "池塘场景：当前模型为保守估计/有限适用，存在明显漏检，不能视为准确鱼数。"
    if scene == "trout":
        return "虹鳟场景：使用冻结 v1 模型；仍可能出现漏检和轨迹 ID 切换。"
    return "未识别场景：结果仅用于课程演示，其他养殖场景性能可能明显下降。"


def scene_banner(scene: str) -> str:
    if scene == "pond":
        return "POND: conservative estimate - not an exact fish count"
    if scene == "trout":
        return "TROUT: frozen v1 - review ID switches"
    return "DEMO ONLY: scene not validated"


def validate_input_file(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"文件不存在：{path}")
    if not path.is_file():
        raise ValueError(f"所选路径不是文件：{path}")
    kind = classify_source(path)
    if path.stat().st_size <= 0:
        raise ValueError(f"文件为空：{path.name}")
    if kind == "image":
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"图片无法读取，文件可能已损坏：{path.name}")
    else:
        try:
            capture, _ = tc.open_video(path)
            capture.release()
        except Exception as error:
            raise ValueError(f"视频无法读取，文件可能已损坏：{path.name}") from error
    return kind


def validate_settings(settings: ProcessingSettings) -> None:
    model_path = resolve_path(settings.model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"冻结模型不存在：{model_path}")
    tc.validate_tracker(resolve_path(settings.tracker_path))
    tc.validate_codec(settings.video_codec)
    if settings.imgsz < 32:
        raise ValueError("输入尺寸必须不小于 32。")
    if not 0 < settings.confidence_threshold <= 1:
        raise ValueError("检测置信度必须在 (0, 1] 范围内。")
    if not 0 < settings.iou_threshold < 1:
        raise ValueError("NMS IoU 必须在 (0, 1) 范围内。")
    if settings.min_track_seconds <= 0:
        raise ValueError("最小稳定轨迹时长必须大于 0。")
    if settings.max_frames < 0:
        raise ValueError("最大帧数不能为负数。")


def _sanitize_stem(value: str) -> str:
    cleaned = "".join(
        character if character.isalnum() or character in "._-" else "_"
        for character in value.strip()
    ).strip("._")
    return cleaned[:64] or "result"


def create_output_directory(output_root: Path, source: Path) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    stem = _sanitize_stem(source.stem)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
    candidate = output_root / f"{stem}_{stamp}"
    counter = 2
    while candidate.exists():
        candidate = output_root / f"{stem}_{stamp}_{counter}"
        counter += 1
    candidate.mkdir(parents=True)
    return candidate


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    return "0" if torch.cuda.is_available() else "cpu"


def load_yolo(model_path: Path):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / "config"))
    from ultralytics import YOLO

    return YOLO(str(model_path))


def _notify(
    callback: ProgressCallback | None,
    percent: int,
    image: np.ndarray | None,
    message: str,
) -> None:
    if callback is not None:
        callback(max(0, min(100, int(percent))), image, message)


def _draw_image_annotations(
    image: np.ndarray,
    boxes: list[dict[str, object]],
    scene: str,
) -> np.ndarray:
    annotated = image.copy()
    for index, box in enumerate(boxes, start=1):
        x1, y1, x2, y2 = (round(float(value)) for value in box["bbox"])
        confidence = float(box["confidence"])
        color = (42, 170, 104)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"fish {confidence:.2f}"
        text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        label_y = max(y1, text_size[1] + 6)
        cv2.rectangle(
            annotated,
            (x1, label_y - text_size[1] - 6),
            (x1 + text_size[0] + 6, label_y),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 3, label_y - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    height, width = annotated.shape[:2]
    banner = f"Detections: {len(boxes)} | {scene.upper()}"
    cv2.rectangle(annotated, (0, 0), (width, 54), (15, 23, 42), -1)
    cv2.putText(
        annotated,
        banner,
        (14, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        min(0.8, max(0.48, width / 1400)),
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    _draw_scene_banner(annotated, scene)
    return annotated


def _draw_scene_banner(image: np.ndarray, scene: str) -> None:
    height, width = image.shape[:2]
    text = scene_banner(scene)
    scale = 0.50 if width >= 720 else 0.38
    text_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    y1 = max(0, height - text_size[1] - 18)
    cv2.rectangle(image, (0, y1), (min(width, text_size[0] + 26), height), (15, 23, 42), -1)
    cv2.putText(
        image,
        text,
        (10, height - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (255, 208, 96) if scene == "pond" else (210, 225, 240),
        1,
        cv2.LINE_AA,
    )


def _box_payload(box: dict[str, object], width: int, height: int) -> dict[str, object]:
    x1, y1, x2, y2 = (float(value) for value in box["bbox"])
    return {
        "confidence": round(float(box["confidence"]), 6),
        "bbox_xyxy": [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)],
        "bbox_xywh_normalized": [
            round(((x1 + x2) / 2) / width, 6),
            round(((y1 + y2) / 2) / height, 6),
            round((x2 - x1) / width, 6),
            round((y2 - y1) / height, 6),
        ],
    }


def process_image(
    source: Path,
    settings: ProcessingSettings,
    output_root: str | Path,
    scene_override: str = "auto",
    progress_callback: ProgressCallback | None = None,
    cancel_check: CancelCheck | None = None,
) -> ProcessingResult:
    source = resolve_path(source)
    validate_input_file(source)
    validate_settings(settings)
    output_dir = create_output_directory(resolve_output_root(output_root), source)
    try:
        _raise_if_cancelled(cancel_check)
        _notify(progress_callback, 5, None, "正在加载冻结模型…")
        model_path = resolve_path(settings.model_path)
        device = _resolve_device(settings.device)
        model = load_yolo(model_path)
        _raise_if_cancelled(cancel_check)
        image = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"图片无法读取：{source.name}")
        height, width = image.shape[:2]
        scene = resolve_scene(source, scene_override)
        _raise_if_cancelled(cancel_check)
        _notify(progress_callback, 40, None, "正在执行 YOLO 检测…")
        started = time.perf_counter()
        result = model.predict(
            source=image,
            imgsz=settings.imgsz,
            conf=settings.confidence_threshold,
            iou=settings.iou_threshold,
            device=device,
            verbose=False,
        )[0]
        elapsed = time.perf_counter() - started
        _raise_if_cancelled(cancel_check)
        boxes = tc.box_records(result)
        annotated = _draw_image_annotations(image, boxes, scene)
        annotated_path = output_dir / "annotated.jpg"
        tc.write_image_safely(annotated_path, annotated)
        detections = [
            {"index": index, **_box_payload(box, width, height)}
            for index, box in enumerate(boxes, start=1)
        ]
        csv_path = output_dir / "detections.csv"
        with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=(
                    "index",
                    "confidence",
                    "x1",
                    "y1",
                    "x2",
                    "y2",
                ),
            )
            writer.writeheader()
            for detection in detections:
                writer.writerow(
                    {
                        "index": detection["index"],
                        "confidence": detection["confidence"],
                        "x1": detection["bbox_xyxy"][0],
                        "y1": detection["bbox_xyxy"][1],
                        "x2": detection["bbox_xyxy"][2],
                        "y2": detection["bbox_xyxy"][3],
                    }
                )
        json_path = output_dir / "detections.json"
        payload = {
            "kind": "image",
            "source": str(source),
            "scene": scene,
            "scene_notice": scene_notice(scene),
            "model": {
                "path": str(model_path),
                "sha256": sha256_file(model_path),
            },
            "settings": {
                "imgsz": settings.imgsz,
                "confidence_threshold": settings.confidence_threshold,
                "iou_threshold": settings.iou_threshold,
                "device": device,
            },
            "count": len(boxes),
            "elapsed_seconds": elapsed,
            "fps": 1.0 / elapsed if elapsed > 0 else 0.0,
            "detections": detections,
            "artifacts": {
                "annotated_image": annotated_path.name,
                "detections_csv": csv_path.name,
                "detections_json": json_path.name,
            },
        }
        json_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        _raise_if_cancelled(cancel_check)
        result_data = ProcessingResult(
            kind="image",
            source=source,
            output_dir=output_dir,
            scene=scene,
            scene_notice=scene_notice(scene),
            count=len(boxes),
            elapsed_seconds=elapsed,
            fps=1.0 / elapsed if elapsed > 0 else 0.0,
            frame_count=1,
            artifacts={
                "preview_image": annotated_path,
                "annotated": annotated_path,
                "json": json_path,
                "csv": csv_path,
                "counts_csv": csv_path,
                "summary_json": json_path,
            },
        )
        _notify(progress_callback, 100, annotated, f"处理完成：检测到 {len(boxes)} 条鱼。")
        return result_data
    except Exception:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise


def process_video(
    source: Path,
    settings: ProcessingSettings,
    output_root: str | Path,
    scene_override: str = "auto",
    progress_callback: ProgressCallback | None = None,
    cancel_check: CancelCheck | None = None,
) -> ProcessingResult:
    source = resolve_path(source)
    validate_input_file(source)
    validate_settings(settings)
    output_dir = create_output_directory(resolve_output_root(output_root), source)
    try:
        _raise_if_cancelled(cancel_check)
        model_path = resolve_path(settings.model_path)
        tracker_path = resolve_path(settings.tracker_path)
        tracker_config = tc.validate_tracker(tracker_path)
        detector_conf, effective_tracker = tc.resolve_tracker_thresholds(
            tracker_config,
            settings.confidence_threshold,
        )
        effective_tracker_path = output_dir / "effective_tracker.yaml"
        effective_tracker_path.write_text(
            yaml.safe_dump(effective_tracker, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        device = _resolve_device(settings.device)
        model = load_yolo(model_path)
        _raise_if_cancelled(cancel_check)
        scene = resolve_scene(source, scene_override)
        capture, video_info = tc.open_video(source)
        fps = float(video_info["fps"])
        width = int(video_info["width"])
        height = int(video_info["height"])
        source_frames = int(video_info["frame_count"])
        frame_limit = (
            min(source_frames, settings.max_frames)
            if settings.max_frames and source_frames > 0
            else (settings.max_frames or source_frames)
        )
        frame_records: list[dict[str, object]] = []
        last_preview: np.ndarray | None = None
        _notify(progress_callback, 5, None, "正在执行 YOLO + ByteTrack 逐帧跟踪…")
        tracking_started = time.perf_counter()
        frame_index = 0
        try:
            while True:
                _raise_if_cancelled(cancel_check)
                if frame_limit and frame_index >= frame_limit:
                    break
                success, frame = capture.read()
                if not success:
                    break
                result = model.track(
                    frame,
                    persist=True,
                    tracker=str(effective_tracker_path),
                    imgsz=settings.imgsz,
                    conf=detector_conf,
                    iou=settings.iou_threshold,
                    device=device,
                    verbose=False,
                )[0]
                _raise_if_cancelled(cancel_check)
                boxes = tc.box_records(result)
                frame_records.append({"frame_index": frame_index, "boxes": boxes})
                last_preview = frame
                if frame_index == 0 or frame_index % 5 == 0:
                    if source_frames > 0:
                        percent = 6 + int(54 * min(frame_index + 1, source_frames) / source_frames)
                    else:
                        percent = min(55, 6 + frame_index // 10)
                    _notify(
                        progress_callback,
                        percent,
                        frame,
                        f"正在跟踪：已处理 {frame_index + 1} 帧",
                    )
                frame_index += 1
        finally:
            capture.release()
        if not frame_records:
            raise RuntimeError("视频没有可处理的帧，文件可能损坏。")
        _raise_if_cancelled(cancel_check)
        tracking_elapsed = time.perf_counter() - tracking_started
        tracks = tc.compute_track_stats(frame_records, fps)
        min_track_frames = max(1, math.ceil(settings.min_track_seconds * fps))
        stable_ids = tc.apply_stable_filter(frame_records, tracks, min_track_frames)
        quality = tc.summarize_detection_quality(frame_records, width, height)

        counts_path = output_dir / "counts.csv"
        tracks_path = output_dir / "tracks.csv"
        curve_path = output_dir / "count_curve.png"
        tc.write_counts_csv(counts_path, frame_records, fps)
        tc.write_tracks_csv(tracks_path, tracks, stable_ids)
        tc.create_count_curve(curve_path, frame_records, fps)

        annotated_path = output_dir / "annotated.mp4"
        preview_path = output_dir / "preview.jpg"
        render_started = time.perf_counter()
        capture, _ = tc.open_video(source)
        writer, actual_codec = tc.open_video_writer(
            annotated_path,
            fps,
            (width, height),
            settings.video_codec,
        )
        processed_frames = len(frame_records)
        preview_index = min(processed_frames // 2, processed_frames - 1)
        try:
            for frame_index, record in enumerate(frame_records):
                _raise_if_cancelled(cancel_check)
                success, frame = capture.read()
                if not success:
                    break
                annotated = tc.draw_annotated_frame(
                    frame,
                    record["boxes"],
                    stable_ids,
                    frame_index,
                    fps,
                    int(record["stable_count"]),
                    int(record["raw_track_count"]),
                    list(quality["flags"]),
                )
                _draw_scene_banner(annotated, scene)
                writer.write(annotated)
                if frame_index == preview_index:
                    tc.write_image_safely(preview_path, annotated)
                    _notify(progress_callback, 85, annotated, "正在生成标注视频…")
                elif frame_index % 10 == 0:
                    percent = 60 + int(38 * (frame_index + 1) / processed_frames)
                    _notify(progress_callback, percent, None, f"正在渲染：{frame_index + 1}/{processed_frames} 帧")
        finally:
            capture.release()
            writer.release()
        _raise_if_cancelled(cancel_check)
        render_elapsed = time.perf_counter() - render_started

        stable_counts = [int(record["stable_count"]) for record in frame_records]
        raw_counts = [int(record["raw_track_count"]) for record in frame_records]
        summary = {
            "kind": "video",
            "source": str(source),
            "scene": scene,
            "scene_notice": scene_notice(scene),
            "model": {
                "path": str(model_path),
                "sha256": sha256_file(model_path),
            },
            "video": {
                "fps": fps,
                "width": width,
                "height": height,
                "source_frame_count": source_frames,
                "processed_frames": processed_frames,
                "processed_duration_seconds": processed_frames / fps,
            },
            "settings": {
                "imgsz": settings.imgsz,
                "confidence_threshold": settings.confidence_threshold,
                "detector_inference_conf": detector_conf,
                "iou_threshold": settings.iou_threshold,
                "min_track_seconds": settings.min_track_seconds,
                "device": device,
            },
            "tracker": {
                "config": str(tracker_path),
                "effective_config": str(effective_tracker_path),
                "config_values": tracker_config,
                "effective_values": effective_tracker,
            },
            "counts": {
                "raw_unique_tracks": len(tracks),
                "stable_track_count": len(stable_ids),
                "short_track_count": len(tracks) - len(stable_ids),
                "peak_raw_count": max(raw_counts, default=0),
                "peak_stable_count": max(stable_counts, default=0),
                "last_stable_count": stable_counts[-1],
                "mean_raw_count": sum(raw_counts) / len(raw_counts),
                "mean_stable_count": sum(stable_counts) / len(stable_counts),
            },
            "detection_quality": quality,
            "timing": {
                "tracking_seconds": tracking_elapsed,
                "rendering_seconds": render_elapsed,
                "total_seconds": tracking_elapsed + render_elapsed,
                "tracking_fps": processed_frames / tracking_elapsed if tracking_elapsed > 0 else 0.0,
                "processing_fps": processed_frames / (tracking_elapsed + render_elapsed)
                if tracking_elapsed + render_elapsed > 0
                else 0.0,
            },
            "video_codec": actual_codec,
            "artifacts": {
                "annotated_video": annotated_path.name,
                "counts_csv": counts_path.name,
                "tracks_csv": tracks_path.name,
                "summary_json": "summary.json",
                "count_curve": curve_path.name,
                "preview_image": preview_path.name,
                "effective_tracker": effective_tracker_path.name,
            },
        }
        summary_path = output_dir / "summary.json"
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        _raise_if_cancelled(cancel_check)
        total_elapsed = tracking_elapsed + render_elapsed
        result_data = ProcessingResult(
            kind="video",
            source=source,
            output_dir=output_dir,
            scene=scene,
            scene_notice=scene_notice(scene),
            count=stable_counts[-1],
            elapsed_seconds=total_elapsed,
            fps=processed_frames / total_elapsed if total_elapsed > 0 else 0.0,
            frame_count=processed_frames,
            artifacts={
                "preview_image": preview_path,
                "annotated": annotated_path,
                "json": summary_path,
                "csv": counts_path,
                "counts_csv": counts_path,
                "tracks_csv": tracks_path,
                "summary_json": summary_path,
                "count_curve": curve_path,
            },
            raw_unique_tracks=len(tracks),
            stable_unique_tracks=len(stable_ids),
            peak_stable_count=max(stable_counts, default=0),
            mean_stable_count=sum(stable_counts) / len(stable_counts),
            actual_video_codec=actual_codec,
        )
        final_preview = cv2.imdecode(np.fromfile(preview_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        _notify(
            progress_callback,
            100,
            final_preview if final_preview is not None else last_preview,
            f"处理完成：末帧稳定数量 {stable_counts[-1]}，视频内稳定轨迹 {len(stable_ids)} 条。",
        )
        return result_data
    except Exception:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise


def process_media(
    source: str | Path,
    settings: ProcessingSettings | None = None,
    output_root: str | Path | None = None,
    scene_override: str = "auto",
    progress_callback: ProgressCallback | None = None,
    cancel_check: CancelCheck | None = None,
) -> ProcessingResult:
    source_path = resolve_path(source)
    _raise_if_cancelled(cancel_check)
    kind = validate_input_file(source_path)
    _raise_if_cancelled(cancel_check)
    effective_settings = settings or ProcessingSettings()
    root = resolve_output_root(output_root)
    if kind == "image":
        return process_image(
            source_path,
            effective_settings,
            root,
            scene_override,
            progress_callback,
            cancel_check,
        )
    return process_video(
        source_path,
        effective_settings,
        root,
        scene_override,
        progress_callback,
        cancel_check,
    )
