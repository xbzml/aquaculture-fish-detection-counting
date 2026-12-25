from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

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
    median_stable_count: float = 0.0
    last_stable_count: int = 0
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
        device = _resolve_device(settings.device)
        scene = resolve_scene(source, scene_override)

        def annotate_scene(annotated: np.ndarray, _frame_index: int) -> np.ndarray:
            _draw_scene_banner(annotated, scene)
            return annotated

        preview_path = output_dir / "preview.jpg"
        try:
            outcome = tc.process_video_core(
                source=source,
                model_path=model_path,
                tracker_path=tracker_path,
                output_dir=output_dir,
                imgsz=settings.imgsz,
                confidence_threshold=settings.confidence_threshold,
                iou_threshold=settings.iou_threshold,
                min_track_seconds=settings.min_track_seconds,
                video_codec=settings.video_codec,
                device=device,
                max_frames=settings.max_frames,
                sample_times=[],
                scene=scene,
                progress_callback=progress_callback,
                cancel_check=cancel_check,
                frame_annotator=annotate_scene,
                preview_image_path=preview_path,
                model_loader=load_yolo,
                command=None,
                progress_interval=5,
            )
        except tc.VideoProcessingCancelled as error:
            raise ProcessingCancelled(str(error)) from error

        summary_path = outcome.summary_path
        counts_path = outcome.artifacts["counts_csv"]
        tracks_path = outcome.artifacts["tracks_csv"]
        curve_path = outcome.artifacts["count_curve"]
        annotated_path = outcome.artifacts["annotated"]
        effective_tracker_path = outcome.artifacts["effective_tracker"]
        result_data = ProcessingResult(
            kind="video",
            source=source,
            output_dir=output_dir,
            scene=scene,
            scene_notice=scene_notice(scene),
            count=outcome.reported_count,
            elapsed_seconds=outcome.elapsed_seconds,
            fps=outcome.fps,
            frame_count=outcome.frame_count,
            artifacts={
                "preview_image": preview_path,
                "annotated": annotated_path,
                "json": summary_path,
                "csv": counts_path,
                "counts_csv": counts_path,
                "tracks_csv": tracks_path,
                "summary_json": summary_path,
                "count_curve": curve_path,
                "effective_tracker": effective_tracker_path,
            },
            raw_unique_tracks=outcome.raw_unique_tracks,
            stable_unique_tracks=outcome.stable_unique_tracks,
            peak_stable_count=outcome.peak_stable_count,
            mean_stable_count=outcome.mean_stable_count,
            median_stable_count=outcome.median_stable_count,
            last_stable_count=outcome.last_stable_count,
            actual_video_codec=outcome.actual_video_codec,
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
