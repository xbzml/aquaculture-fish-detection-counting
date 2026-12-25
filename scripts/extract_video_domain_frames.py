from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT.parent / "实验数据" / "视频域数据集"
DEFAULT_VIDEOS = (
    (
        "pond",
        PROJECT_ROOT.parent
        / "实验数据"
        / "测试视频"
        / "实验视频"
        / "pond_fish_portrait.mp4",
    ),
    (
        "trout",
        PROJECT_ROOT.parent
        / "实验数据"
        / "测试视频"
        / "实验视频"
        / "rainbow_trout_pond.mp4",
    ),
    (
        "salmon",
        PROJECT_ROOT.parent
        / "实验数据"
        / "测试视频"
        / "实验视频"
        / "salmon_tank_high_density.mp4",
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract temporally grouped calibration and holdout frames."
    )
    parser.add_argument(
        "--video",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="Video label and path; defaults to the three project test videos.",
    )
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--train-count", type=int, default=30)
    parser.add_argument("--val-count", type=int, default=10)
    parser.add_argument("--test-count", type=int, default=10)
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


def parse_videos(values: list[str]) -> list[tuple[str, Path]]:
    if not values:
        return [(label, path) for label, path in DEFAULT_VIDEOS]
    videos: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for value in values:
        if "=" not in value:
            raise ValueError(f"Video must use LABEL=PATH format: {value}")
        label, raw_path = value.split("=", 1)
        if not label or any(
            character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
            for character in label
        ):
            raise ValueError(f"Invalid video label: {label}")
        if label in seen:
            raise ValueError(f"Duplicate video label: {label}")
        seen.add(label)
        path = resolve_path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"Video not found: {path}")
        videos.append((label, path))
    return videos


def choose_indices(
    frame_count: int,
    split_counts: dict[str, int],
) -> dict[str, list[int]]:
    if frame_count <= 0:
        raise ValueError("Video frame count must be positive")
    boundaries = {
        "train": (0.0, 0.58),
        "val": (0.61, 0.78),
        "test": (0.81, 1.0),
    }
    selected: dict[str, list[int]] = {}
    used: set[int] = set()
    for split, (start_ratio, end_ratio) in boundaries.items():
        start = math.floor(frame_count * start_ratio)
        end = math.ceil(frame_count * end_ratio) - 1
        count = split_counts[split]
        if count < 1 or end < start:
            raise ValueError(f"Not enough frames for split: {split}")
        indices = np.linspace(start, end, count, endpoint=True)
        indices = sorted({min(frame_count - 1, max(0, int(round(value)))) for value in indices})
        if len(indices) < count:
            raise ValueError(f"Could not select {count} distinct frames for split: {split}")
        if used & set(indices):
            raise ValueError(f"Frame overlap between temporal groups: {split}")
        used.update(indices)
        selected[split] = indices
    return selected


def write_image(path: Path, image: np.ndarray) -> None:
    success, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not success:
        raise RuntimeError(f"Unable to encode image: {path}")
    encoded.tofile(path)


def validate_video_metadata(
    fps: float,
    width: int,
    height: int,
    frame_count: int,
) -> None:
    if fps <= 0:
        raise ValueError("Video FPS must be greater than zero")
    if width <= 0 or height <= 0:
        raise ValueError("Video width and height must be greater than zero")
    if frame_count <= 0:
        raise ValueError("Video frame count must be greater than zero")


def extract_frames(args: argparse.Namespace) -> Path:
    if args.train_count < 1 or args.val_count < 1 or args.test_count < 1:
        raise ValueError("frame counts for all splits must be positive")
    videos = parse_videos(args.video)
    output_dir = resolve_path(args.output)
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    staging_dir = output_dir.with_name(
        f".{output_dir.name}.{os.getpid()}.tmp"
    )
    if staging_dir.exists():
        raise FileExistsError(f"Staging directory already exists: {staging_dir}")

    split_counts = {
        "train": args.train_count,
        "val": args.val_count,
        "test": args.test_count,
    }
    manifest: dict[str, object] = {
        "schema_version": 1,
        "created_at": datetime.now().astimezone().isoformat(),
        "split_counts_per_video": split_counts,
        "grouping": {
            "train": "first approximately 60 percent of each video",
            "val": "middle approximately 20 percent with boundary gaps",
            "test": "last approximately 20 percent with boundary gaps",
        },
        "videos": [],
        "frames": [],
    }

    try:
        for split in ("train", "val", "test"):
            (staging_dir / "images" / split).mkdir(parents=True, exist_ok=False)
            (staging_dir / "labels" / split).mkdir(parents=True, exist_ok=False)

        for label, video_path in videos:
            capture = cv2.VideoCapture(str(video_path))
            if not capture.isOpened():
                capture.release()
                raise ValueError(f"Unable to open video: {video_path}")
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            validate_video_metadata(fps, width, height, frame_count)
            indices = choose_indices(frame_count, split_counts)
            targets = {
                frame_index: split
                for split, split_indices in indices.items()
                for frame_index in split_indices
            }
            written: set[int] = set()
            try:
                for frame_index in range(frame_count):
                    success, frame = capture.read()
                    if not success:
                        break
                    split = targets.get(frame_index)
                    if split is None:
                        continue
                    file_name = f"{label}_{frame_index:06d}.jpg"
                    relative_path = f"images/{split}/{file_name}"
                    write_image(staging_dir / relative_path, frame)
                    manifest["frames"].append(
                        {
                            "video": label,
                            "split": split,
                            "source_frame": frame_index,
                            "timestamp_seconds": frame_index / fps,
                            "file": relative_path,
                        }
                    )
                    written.add(frame_index)
            finally:
                capture.release()
            missing = set(targets) - written
            if missing:
                raise RuntimeError(
                    f"Could not extract {len(missing)} frames from {video_path}"
                )
            manifest["videos"].append(
                {
                    "label": label,
                    "path": str(video_path),
                    "sha256": sha256_file(video_path),
                    "fps": fps,
                    "width": width,
                    "height": height,
                    "frame_count": frame_count,
                    "selected_frames": indices,
                }
            )

        data_config = {
            "path": ".",
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": {0: "fish"},
        }
        (staging_dir / "data.yaml").write_text(
            yaml.safe_dump(data_config, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        (staging_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (staging_dir / "LABELING_REQUIRED.md").write_text(
            "# 视频域数据集尚未标注\n\n"
            "本目录中的图像已按时间段划分，但 `labels/` 为空。"
            "在完成 YOLO 格式人工框标注前，不得运行训练或报告视频域 mAP。\n\n"
            "- `train`：用于域适应训练的校准帧。\n"
            "- `val`：用于选择检测和跟踪参数的校准帧。\n"
            "- `test`：留出帧，只有模型和参数冻结后才能标注和评估。\n",
            encoding="utf-8",
        )
        staging_dir.rename(output_dir)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    print(f"Video-domain frames extracted: {output_dir}")
    return output_dir


def main() -> int:
    args = parse_args()
    try:
        extract_frames(args)
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError, yaml.YAMLError) as error:
        print(str(error), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
