from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "video_domain_dataset"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run detection diagnostics without claiming mAP without labels."
    )
    parser.add_argument("--model", default=str(PROJECT_ROOT / "models" / "best.pt"))
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--split", default="val", choices=("train", "val", "test"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--output-root", default="runs/video_domain")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--device", default="0")
    return parser.parse_args()


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def validate_name(name: str) -> None:
    if not name or any(
        character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
        for character in name
    ):
        raise ValueError("Run name may contain only letters, numbers, dot, dash and underscore")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_image_safely(path: Path) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to read image: {path}")
    return image


def write_image_safely(path: Path, image: np.ndarray) -> None:
    success, encoded = cv2.imencode(path.suffix, image)
    if not success:
        raise RuntimeError(f"Unable to encode image: {path}")
    encoded.tofile(path)


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["video"])].append(row)
    result: dict[str, object] = {}
    for video, items in sorted(grouped.items()):
        counts = [int(item["box_count"]) for item in items]
        confidences = [
            float(item["mean_confidence"])
            for item in items
            if int(item["box_count"]) > 0
        ]
        areas = [
            float(item["mean_box_area_ratio"])
            for item in items
            if int(item["box_count"]) > 0
        ]
        result[video] = {
            "images": len(items),
            "images_with_detections": sum(1 for value in counts if value > 0),
            "total_boxes": sum(counts),
            "mean_boxes_per_image": statistics.fmean(counts),
            "max_boxes_in_image": max(counts),
            "mean_confidence_on_detected_images": (
                statistics.fmean(confidences) if confidences else 0.0
            ),
            "mean_box_area_ratio_on_detected_images": (
                statistics.fmean(areas) if areas else 0.0
            ),
        }
    return result


def analyze(args: argparse.Namespace) -> Path:
    validate_name(args.name)
    dataset_dir = resolve_path(args.dataset)
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")
    if not 0 < args.conf < 1 or not 0 < args.iou < 1:
        raise ValueError("conf and iou must be between 0 and 1")
    if args.imgsz < 32:
        raise ValueError("imgsz must be at least 32")
    model_path = resolve_path(args.model)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model weight not found: {model_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frames = [
        frame for frame in manifest["frames"] if frame["split"] == args.split
    ]
    if not frames:
        raise ValueError(f"No frames found for split: {args.split}")
    output_dir = resolve_path(args.output_root) / args.name
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    annotated_dir = output_dir / "annotated"
    annotated_dir.mkdir(parents=True)

    os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / "config"))
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    rows: list[dict[str, object]] = []
    for frame in frames:
        image_path = dataset_dir / frame["file"]
        image = read_image_safely(image_path)
        height, width = image.shape[:2]
        result = model.predict(
            image,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            verbose=False,
        )[0]
        confidences = result.boxes.conf.cpu().tolist()
        boxes = result.boxes.xyxy.cpu().tolist()
        area_ratios = []
        for x1, y1, x2, y2 in boxes:
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            area_ratios.append(area / (width * height))
        row = {
            "video": frame["video"],
            "file": frame["file"],
            "source_frame": frame["source_frame"],
            "timestamp_seconds": frame["timestamp_seconds"],
            "box_count": len(boxes),
            "mean_confidence": (
                statistics.fmean(confidences) if confidences else 0.0
            ),
            "max_confidence": max(confidences, default=0.0),
            "mean_box_area_ratio": (
                statistics.fmean(area_ratios) if area_ratios else 0.0
            ),
            "max_box_area_ratio": max(area_ratios, default=0.0),
        }
        rows.append(row)
        write_image_safely(annotated_dir / image_path.name, result.plot())

    csv_path = output_dir / "per_image.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "command": [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
        "evaluation_type": "detection_diagnostics_without_ground_truth",
        "note": "This report cannot replace mAP, recall, or counting error from labeled data.",
        "model": {
            "path": str(model_path),
            "sha256": sha256_file(model_path),
            "size_bytes": model_path.stat().st_size,
        },
        "dataset": {
            "path": str(dataset_dir),
            "manifest": str(manifest_path),
            "split": args.split,
            "images": len(rows),
        },
        "settings": {
            "imgsz": args.imgsz,
            "conf": args.conf,
            "iou": args.iou,
            "device": args.device,
        },
        "by_video": summarize(rows),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Video-frame diagnostics complete: {output_dir}")
    return output_dir


def main() -> int:
    args = parse_args()
    try:
        analyze(args)
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
