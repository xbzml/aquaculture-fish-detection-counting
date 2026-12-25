from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = (
    PROJECT_ROOT.parent
    / "实验数据"
    / "LILA_Community_Fish"
    / "dataset"
    / "data.yaml"
)
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained YOLO detector on a named dataset split."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--name", default="yolov8n_fish_test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", default="runs/eval")
    return parser.parse_args()


def resolve_project_path(value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def resolve_model(value: str) -> Path:
    path = resolve_project_path(value)
    if not path.is_file():
        raise FileNotFoundError(f"Model weight not found: {path}")
    return path


def label_directory(image_directory: Path) -> Path:
    parts = list(image_directory.parts)
    if "images" not in parts:
        raise ValueError(
            f"Image directory must contain an 'images' path component: {image_directory}"
        )
    index = len(parts) - 1 - parts[::-1].index("images")
    parts[index] = "labels"
    return Path(*parts)


def validate_data_config(path: Path, split: str) -> tuple[Path, list[Path]]:
    if not path.is_file():
        raise FileNotFoundError(f"Data config not found: {path}")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("data.yaml must contain a YAML mapping")
    if not config.get(split):
        raise ValueError(f"data.yaml is missing required split: {split}")
    names = config.get("names")
    name_values = names.values() if isinstance(names, dict) else names
    if not isinstance(name_values, (dict, list, tuple)) and not hasattr(
        name_values, "__iter__"
    ):
        raise ValueError("data.yaml must define class names")
    if "fish" not in [str(name) for name in name_values]:
        raise ValueError("Dataset must contain a class named 'fish'")

    raw_root = Path(str(config.get("path", ".")))
    dataset_root = (
        raw_root.resolve()
        if raw_root.is_absolute()
        else (path.parent / raw_root).resolve()
    )
    raw_split = config[split]
    raw_paths = raw_split if isinstance(raw_split, list) else [raw_split]
    split_paths: list[Path] = []
    for raw_path in raw_paths:
        split_path = Path(str(raw_path))
        if not split_path.is_absolute():
            split_path = dataset_root / split_path
        if not split_path.is_dir():
            raise FileNotFoundError(f"Dataset split directory not found: {split_path}")
        label_path = label_directory(split_path)
        if not label_path.is_dir():
            raise FileNotFoundError(f"Dataset label directory not found: {label_path}")
        images = [
            image
            for image in split_path.iterdir()
            if image.is_file() and image.suffix.lower() in IMAGE_EXTENSIONS
        ]
        missing_labels = [
            image.name
            for image in images
            if not (label_path / image.with_suffix(".txt").name).is_file()
        ]
        if missing_labels:
            raise ValueError(
                f"Dataset split '{split}' has {len(missing_labels)} images without labels in {split_path}"
            )
        split_paths.append(split_path.resolve())
    return dataset_root, split_paths


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize_split(split_paths: list[Path]) -> dict[str, int]:
    images: list[Path] = []
    labels: list[Path] = []
    for image_dir in split_paths:
        label_dir = label_directory(image_dir)
        images.extend(
            path
            for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        labels.extend(path for path in label_dir.glob("*.txt") if path.is_file())
    instance_count = 0
    for label in labels:
        instance_count += sum(
            1
            for line in label.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    return {
        "images": len(images),
        "label_files": len(labels),
        "annotated_instances": instance_count,
    }


def write_json(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def evaluate(args: argparse.Namespace) -> Path:
    model_path = resolve_model(args.model)
    data_path = resolve_project_path(args.data)
    dataset_root, split_paths = validate_data_config(data_path, args.split)
    split_summary = summarize_split(split_paths)
    project_dir = resolve_project_path(args.project)
    output_dir = project_dir / args.name

    os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / "config"))
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    parameter_count = sum(parameter.numel() for parameter in model.model.parameters())
    original_cwd = Path.cwd()
    os.chdir(dataset_root)
    try:
        results = model.val(
            data=str(data_path),
            split=args.split,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            project=str(project_dir),
            name=args.name,
            exist_ok=True,
            plots=True,
            verbose=True,
        )
    finally:
        os.chdir(original_cwd)

    speed_ms = {key: float(value) for key, value in results.speed.items()}
    inference_ms = speed_ms.get("inference", 0.0)
    pipeline_ms = sum(
        speed_ms.get(key, 0.0)
        for key in ("preprocess", "inference", "postprocess")
    )
    report = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "command": [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
        "model": {
            "path": str(model_path),
            "size_bytes": model_path.stat().st_size,
            "parameters": parameter_count,
            "sha256": sha256_file(model_path),
        },
        "dataset": {
            "data_yaml": str(data_path),
            "root": str(dataset_root),
            "split": args.split,
            "image_directories": [str(path) for path in split_paths],
            "label_directories": [str(label_directory(path)) for path in split_paths],
            **split_summary,
        },
        "settings": {
            "imgsz": args.imgsz,
            "batch": args.batch,
            "device": args.device,
        },
        "metrics": {
            "precision": float(results.box.mp),
            "recall": float(results.box.mr),
            "map50": float(results.box.map50),
            "map50_95": float(results.box.map),
        },
        "speed_ms_per_image": speed_ms,
        "fps": {
            "detector_only": 1000.0 / inference_ms if inference_ms > 0 else None,
            "preprocess_inference_postprocess": (
                1000.0 / pipeline_ms if pipeline_ms > 0 else None
            ),
        },
        "output_dir": str(output_dir),
    }
    report_path = output_dir / "evaluation.json"
    write_json(report_path, report)
    write_json(
        PROJECT_ROOT / "logs" / f"evaluation_{args.name}.json",
        report,
    )
    return report_path


def main() -> int:
    args = parse_args()
    if args.imgsz < 32:
        print("imgsz must be at least 32", file=sys.stderr)
        return 2
    if args.batch < 1:
        print("batch must be at least 1", file=sys.stderr)
        return 2
    if not args.name or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-" for character in args.name):
        print("name may contain only letters, numbers, dot, dash and underscore", file=sys.stderr)
        return 2
    try:
        report_path = evaluate(args)
    except (FileNotFoundError, ValueError, yaml.YAMLError) as error:
        print(str(error), file=sys.stderr)
        return 2
    print(f"Evaluation complete: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
