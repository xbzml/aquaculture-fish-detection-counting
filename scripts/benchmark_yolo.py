from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGES = (
    PROJECT_ROOT.parent
    / "实验数据"
    / "LILA_Community_Fish"
    / "dataset"
    / "images"
    / "test"
)
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark YOLO weights under identical GPU conditions."
    )
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help="Model name and weight path; repeat to benchmark multiple models.",
    )
    parser.add_argument("--images", default=str(DEFAULT_IMAGES))
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--name", default="stage3_models")
    return parser.parse_args()


def resolve_project_path(value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_models(
    values: list[str],
) -> list[tuple[str, Path]]:
    models: list[tuple[str, Path]] = []
    seen_labels: set[str] = set()
    for value in values:
        if "=" not in value:
            raise ValueError(f"Model must use LABEL=PATH format: {value}")
        label, raw_path = value.split("=", 1)
        if not label or any(
            character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
            for character in label
        ):
            raise ValueError(f"Invalid model label: {label}")
        if label in seen_labels:
            raise ValueError(f"Duplicate model label: {label}")
        seen_labels.add(label)
        path = resolve_project_path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"Model weight not found: {path}")
        models.append((label, path))
    return models


def collect_images(directory: Path, limit: int) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Image directory not found: {directory}")
    images = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise ValueError(f"No supported images found in: {directory}")
    return images[:limit]


def benchmark_model(
    label: str,
    model_path: Path,
    images: list[Path],
    args: argparse.Namespace,
) -> dict[str, object]:
    import torch
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    parameter_count = sum(parameter.numel() for parameter in model.model.parameters())
    warmup_images = images[: min(16, len(images))]

    for _ in range(args.warmup):
        model.predict(
            source=[str(path) for path in warmup_images],
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            verbose=False,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    round_samples: list[dict[str, float]] = []
    for round_index in range(args.rounds):
        offset = round_index % len(images)
        ordered_images = images[offset:] + images[:offset]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        results = model.predict(
            source=[str(path) for path in ordered_images],
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            verbose=False,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        detector_ms = statistics.fmean(
            result.speed["preprocess"]
            + result.speed["inference"]
            + result.speed["postprocess"]
            for result in results
        )
        round_samples.append(
            {
                "elapsed_seconds": elapsed,
                "end_to_end_ms_per_image": elapsed * 1000 / len(images),
                "end_to_end_fps": len(images) / elapsed,
                "reported_detector_ms_per_image": detector_ms,
                "reported_detector_fps": 1000 / detector_ms,
            }
        )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "label": label,
        "path": str(model_path),
        "size_bytes": model_path.stat().st_size,
        "parameters": parameter_count,
        "sha256": sha256_file(model_path),
        "rounds": round_samples,
        "summary": {
            key: {
                "mean": statistics.fmean(sample[key] for sample in round_samples),
                "stdev": statistics.stdev(
                    sample[key] for sample in round_samples
                )
                if len(round_samples) > 1
                else 0.0,
            }
            for key in round_samples[0]
        },
    }


def main() -> int:
    args = parse_args()
    if not args.name or any(
        character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
        for character in args.name
    ):
        print("name may contain only letters, numbers, dot, dash and underscore", file=sys.stderr)
        return 2
    if args.limit < 1 or args.warmup < 0 or args.rounds < 1:
        print("limit and rounds must be positive; warmup cannot be negative", file=sys.stderr)
        return 2
    if args.imgsz < 32 or args.batch < 1:
        print("imgsz must be at least 32 and batch must be positive", file=sys.stderr)
        return 2

    try:
        models = parse_models(args.model)
        images = collect_images(resolve_project_path(args.images), args.limit)
    except (FileNotFoundError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2

    os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / "config"))
    results = [
        benchmark_model(label, path, images, args)
        for label, path in models
    ]
    report = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "command": [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
        "images": {
            "directory": str(resolve_project_path(args.images)),
            "count": len(images),
        },
        "settings": {
            "imgsz": args.imgsz,
            "batch": args.batch,
            "device": args.device,
            "warmup_rounds": args.warmup,
            "timed_rounds": args.rounds,
        },
        "models": results,
    }
    output_dir = PROJECT_ROOT / "runs" / "benchmark" / args.name
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "benchmark.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Benchmark complete: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
