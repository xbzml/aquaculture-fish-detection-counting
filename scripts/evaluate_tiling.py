from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torchvision.ops import nms
from ultralytics.utils.metrics import ap_per_class


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare full-image inference with a fixed 2x2 overlapping tiling "
            "scheme on a YOLO validation split. This is a standalone experiment. "
            "Metrics use conf=0.001 and the custom ap_per_class aggregation below; "
            "they are intended only for full-vs-tiling relative comparison and "
            "are not directly comparable to evaluate_yolo.py's official metrics."
        )
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--split", default="val", choices=("train", "val", "test"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--tile-overlap", type=float, default=0.20)
    parser.add_argument("--merge-iou", type=float, default=0.50)
    parser.add_argument("--device", default="0")
    parser.add_argument("--output", required=True)
    parser.add_argument("--overwrite", action="store_true")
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


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to read image: {path}")
    return image


def label_directory(image_directory: Path) -> Path:
    parts = list(image_directory.parts)
    if "images" not in parts:
        raise ValueError(
            f"Image directory must contain an 'images' path component: {image_directory}"
        )
    index = len(parts) - 1 - parts[::-1].index("images")
    parts[index] = "labels"
    return Path(*parts)


def resolve_split_paths(data_path: Path, split: str) -> list[Path]:
    config = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("data.yaml must contain a YAML mapping")
    raw_paths = config.get(split)
    if not raw_paths:
        raise ValueError(f"data.yaml is missing required split: {split}")
    if not isinstance(raw_paths, list):
        raw_paths = [raw_paths]
    root = (data_path.parent / Path(str(config.get("path", ".")))).resolve()
    paths = []
    for raw in raw_paths:
        path = Path(str(raw))
        paths.append(path.resolve() if path.is_absolute() else (root / path).resolve())
    return paths


def tile_origins(width: int, height: int, overlap: float) -> list[tuple[int, int]]:
    if not 0 <= overlap < 0.5:
        raise ValueError("tile-overlap must be in [0, 0.5)")
    tile_w = int(round(width * (0.5 + overlap)))
    tile_h = int(round(height * (0.5 + overlap)))
    x_positions = sorted({0, max(0, width - tile_w)})
    y_positions = sorted({0, max(0, height - tile_h)})
    return [(x, y) for y in y_positions for x in x_positions]


def predict_boxes(
    model,
    image: np.ndarray,
    imgsz: int,
    device: str,
    tiled: bool,
    overlap: float,
    merge_iou: float,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    all_boxes: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    if tiled:
        tile_w = int(round(width * (0.5 + overlap)))
        tile_h = int(round(height * (0.5 + overlap)))
        regions = [
            (x, y, x + tile_w, y + tile_h)
            for x, y in tile_origins(width, height, overlap)
        ]
    else:
        regions = [(0, 0, width, height)]

    for x1, y1, x2, y2 in regions:
        result = model.predict(
            source=image[y1:y2, x1:x2],
            imgsz=imgsz,
            conf=0.001,
            iou=0.70,
            device=device,
            verbose=False,
        )[0]
        if result.boxes is None or len(result.boxes) == 0:
            continue
        boxes = result.boxes.xyxy.cpu().numpy().copy()
        boxes[:, [0, 2]] += x1
        boxes[:, [1, 3]] += y1
        all_boxes.append(boxes)
        all_scores.append(result.boxes.conf.cpu().numpy().copy())

    if not all_boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    boxes = np.concatenate(all_boxes)
    scores = np.concatenate(all_scores)
    if tiled and len(boxes) > 1:
        keep = nms(
            torch.from_numpy(boxes),
            torch.from_numpy(scores),
            merge_iou,
        ).numpy()
        boxes, scores = boxes[keep], scores[keep]
    return boxes, scores


def load_ground_truth(label_path: Path, width: int, height: int) -> np.ndarray:
    boxes = []
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        values = line.split()
        if len(values) != 5:
            raise ValueError(f"Invalid label row in {label_path}: {line}")
        _, cx, cy, bw, bh = values
        cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
        boxes.append(
            [
                (cx - bw / 2) * width,
                (cy - bh / 2) * height,
                (cx + bw / 2) * width,
                (cy + bh / 2) * height,
            ]
        )
    return np.asarray(boxes, dtype=np.float32)


def box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    a = torch.from_numpy(boxes_a)
    b = torch.from_numpy(boxes_b)
    tl = torch.maximum(a[:, None, :2], b[None, :, :2])
    br = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (br - tl).clamp(min=0).prod(2)
    area_a = (a[:, 2:] - a[:, :2]).clamp(min=0).prod(1)
    area_b = (b[:, 2:] - b[:, :2]).clamp(min=0).prod(1)
    return (inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)).numpy()


def detection_metrics(
    images: list[tuple[Path, np.ndarray, Path, tuple[int, int]]],
    predictions: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, float]:
    confidences: list[float] = []
    true_positives: list[np.ndarray] = []
    target_classes: list[int] = []
    iou_thresholds = np.linspace(0.5, 0.95, 10)

    for (_, _, label_path, (image_height, image_width)), (pred_boxes, pred_scores) in zip(
        images, predictions, strict=True
    ):
        gt_boxes = load_ground_truth(label_path, image_width, image_height)
        target_classes.extend([0] * len(gt_boxes))
        order = np.argsort(-pred_scores, kind="stable")
        pred_boxes = pred_boxes[order]
        pred_scores = pred_scores[order]
        confidences.extend(pred_scores.tolist())
        ious = box_iou_matrix(pred_boxes, gt_boxes)
        tp = np.zeros((len(pred_boxes), len(iou_thresholds)), dtype=bool)
        for column, threshold in enumerate(iou_thresholds):
            used: set[int] = set()
            for row in range(len(pred_boxes)):
                best_col = -1
                best_iou = 0.0
                for gt_col in range(len(gt_boxes)):
                    if gt_col in used:
                        continue
                    if float(ious[row, gt_col]) > best_iou:
                        best_iou = float(ious[row, gt_col])
                        best_col = gt_col
                if best_col >= 0 and best_iou >= threshold:
                    used.add(best_col)
                    tp[row, column] = True
        true_positives.extend(tp)

    if not true_positives:
        return {"precision": 0.0, "recall": 0.0, "map50": 0.0, "map50_95": 0.0}
    tp_array = np.asarray(true_positives, dtype=bool)
    tp_count, _, precision, recall, _, ap, *_ = ap_per_class(
        tp_array,
        np.asarray(confidences, dtype=np.float32),
        np.zeros(len(confidences), dtype=np.int32),
        np.asarray(target_classes, dtype=np.int32),
    )
    return {
        "precision": float(precision[0]),
        "recall": float(recall[0]),
        "map50": float(ap[0, 0]),
        "map50_95": float(ap[0].mean()),
        "true_positives": int(tp_count[0]),
        "predictions": len(confidences),
        "targets": len(target_classes),
    }


def main() -> int:
    args = parse_args()
    try:
        model_path = resolve_path(args.model)
        data_path = resolve_path(args.data)
        output_dir = resolve_path(args.output)
        if not model_path.is_file():
            raise FileNotFoundError(f"Model weight not found: {model_path}")
        if not data_path.is_file():
            raise FileNotFoundError(f"Data config not found: {data_path}")
        if args.imgsz < 32:
            raise ValueError("imgsz must be at least 32")
        if not 0 <= args.tile_overlap < 0.5:
            raise ValueError("tile-overlap must be in [0, 0.5)")
        if not 0 < args.merge_iou < 1:
            raise ValueError("merge-iou must be in (0, 1)")
        if output_dir.exists() and not args.overwrite:
            raise FileExistsError(f"Output directory already exists: {output_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)

        images: list[tuple[Path, np.ndarray, Path, tuple[int, int]]] = []
        for image_dir in resolve_split_paths(data_path, args.split):
            labels_dir = label_directory(image_dir)
            for image_path in sorted(image_dir.iterdir()):
                if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                image = read_image(image_path)
                label_path = labels_dir / f"{image_path.stem}.txt"
                images.append((image_path, image, label_path, image.shape[:2]))
        if not images:
            raise ValueError("No images found for the requested split")

        os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / "config"))
        from ultralytics import YOLO

        model = YOLO(str(model_path))
        predictions = {"full": [], "tiling_2x2": []}
        for _, image, _, _ in images:
            for key, tiled in (("full", False), ("tiling_2x2", True)):
                predictions[key].append(
                    predict_boxes(
                        model,
                        image,
                        args.imgsz,
                        args.device,
                        tiled,
                        args.tile_overlap,
                        args.merge_iou,
                    )
                )

        results = {
            key: detection_metrics(images, preds)
            for key, preds in predictions.items()
        }
        full = results["full"]
        tiled = results["tiling_2x2"]
        results["comparison"] = {
            "recall_gain": tiled["recall"] - full["recall"],
            "precision_change": tiled["precision"] - full["precision"],
            "passes_gate": bool(
                tiled["recall"] - full["recall"] >= 0.05
                and tiled["precision"] >= 0.40
            ),
            "gate": "Recall improvement >= 5 percentage points and Precision >= 0.40",
        }
        report = {
            "timestamp": datetime.now().astimezone().isoformat(),
            "evaluation": "custom_relative_comparison_only",
            "metric_note": (
                "Full and tiled predictions are scored with conf=0.001 and the "
                "same custom ap_per_class aggregation; use this report only to "
                "compare the two inference modes, not as a replacement for "
                "evaluate_yolo.py validation metrics."
            ),
            "model": {
                "path": str(model_path),
                "sha256": sha256_file(model_path),
                "size_bytes": model_path.stat().st_size,
            },
            "data": str(data_path),
            "split": args.split,
            "images": len(images),
            "settings": {
                "imgsz": args.imgsz,
                "tile_grid": "2x2",
                "tile_overlap": args.tile_overlap,
                "merge_iou": args.merge_iou,
                "confidence_floor": 0.001,
                "per_tile_nms_iou": 0.70,
            },
            "results": results,
        }
        (output_dir / "tiling_comparison.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0
    except (
        FileNotFoundError,
        FileExistsError,
        ValueError,
        RuntimeError,
        yaml.YAMLError,
    ) as error:
        print(str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
