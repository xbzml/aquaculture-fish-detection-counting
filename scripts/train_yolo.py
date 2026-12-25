from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import platform
import re
import sys
import traceback
from datetime import datetime
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from validate_yolo_labels import validate_data_file

DEFAULT_DATA = (
    PROJECT_ROOT.parent
    / "实验数据"
    / "LILA_Community_Fish"
    / "dataset"
    / "data.yaml"
)
DEFAULT_MODEL = PROJECT_ROOT / "models" / "yolov8n.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLO detector for fish.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--name", default="smoke_yolov8n")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument(
        "--optimizer",
        default="auto",
        choices=("auto", "SGD", "Adam", "AdamW", "NAdam", "RAdam"),
    )
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--freeze", type=int, default=None)
    parser.add_argument(
        "--allow-unlabeled",
        action="store_true",
        help="Allow images without label files; use only for explicit background negatives.",
    )
    parser.add_argument("--project", default="runs/train")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def resolve_project_path(value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def resolve_model(value: str) -> str:
    candidate = Path(value)
    path = candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
    if path.is_file():
        return str(path.resolve())
    if not candidate.suffix and not any(separator in value for separator in ("/", "\\")):
        return value
    if candidate.suffix == ".pt" and not any(separator in value for separator in ("/", "\\")):
        return value
    raise FileNotFoundError(f"Model weight not found: {path}")


def parse_dataset_names(raw_names: object) -> dict[str, str]:
    if isinstance(raw_names, dict):
        return {str(key): str(value) for key, value in raw_names.items()}
    if isinstance(raw_names, list):
        return {str(index): str(value) for index, value in enumerate(raw_names)}
    raise ValueError("data.yaml must define names as a list or mapping")


def resolve_split_directories(
    config: dict[str, object],
    dataset_root: Path,
    key: str,
) -> list[Path]:
    raw_value = config.get(key)
    if not raw_value:
        raise ValueError(f"data.yaml is missing required split: {key}")
    raw_paths = raw_value if isinstance(raw_value, list) else [raw_value]
    resolved: list[Path] = []
    for raw_path in raw_paths:
        split_path = Path(str(raw_path))
        if not split_path.is_absolute():
            split_path = dataset_root / split_path
        if not split_path.is_dir():
            raise FileNotFoundError(f"Dataset split directory not found: {split_path}")
        resolved.append(split_path.resolve())
    if not resolved:
        raise ValueError(f"data.yaml split '{key}' must contain at least one path")
    return resolved


def load_dataset_config(path: Path) -> tuple[dict[str, str], Path]:
    if not path.is_file():
        raise FileNotFoundError(f"Data config not found: {path}")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("data.yaml must contain a YAML mapping")
    names = parse_dataset_names(config.get("names"))
    if "fish" not in names.values():
        raise ValueError("Dataset must contain a class named 'fish'")
    raw_root = Path(str(config.get("path", ".")))
    dataset_root = (
        raw_root.resolve()
        if raw_root.is_absolute()
        else (path.parent / raw_root).resolve()
    )
    for key in ("train", "val"):
        resolve_split_directories(config, dataset_root, key)
    return names, dataset_root


def build_options(args: argparse.Namespace) -> dict[str, object]:
    data_path = resolve_project_path(args.data)
    dataset_names, dataset_root = load_dataset_config(data_path)
    model = resolve_model(args.model)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.name):
        raise ValueError("Run name may contain only letters, numbers, dot, dash and underscore")
    if args.epochs < 1:
        raise ValueError("epochs must be at least 1")
    if not 0 < args.fraction <= 1:
        raise ValueError("fraction must be greater than 0 and at most 1")
    if args.imgsz < 32:
        raise ValueError("imgsz must be at least 32")
    if args.batch < 1:
        raise ValueError("batch must be at least 1")
    if not 0 < args.lr0 <= 1:
        raise ValueError("lr0 must be greater than 0 and at most 1")
    if args.freeze is not None and args.freeze < 0:
        raise ValueError("freeze must be zero or a positive layer count")

    return {
        "model": model,
        "data": str(data_path),
        "name": args.name,
        "project": str(resolve_project_path(args.project)),
        "epochs": args.epochs,
        "fraction": args.fraction,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "workers": args.workers,
        "seed": args.seed,
        "patience": args.patience,
        "optimizer": args.optimizer,
        "lr0": args.lr0,
        "freeze": args.freeze,
        "allow_unlabeled": args.allow_unlabeled,
        "dataset_names": dataset_names,
        "dataset_root": str(dataset_root),
    }


def collect_versions() -> dict[str, str]:
    import torch
    import torchvision
    import ultralytics
    import yaml as installed_yaml

    return {
        "timestamp": datetime.now().astimezone().isoformat(),
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_build": torch.version.cuda or "unknown",
        "cuda_available": str(torch.cuda.is_available()),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only",
        "ultralytics": ultralytics.__version__,
        "pyyaml": installed_yaml.__version__,
    }


def validate_training_labels(options: dict[str, object]) -> None:
    report = validate_data_file(Path(str(options["data"])), ["train", "val"])
    errors = list(report["errors"])
    ignored_errors = [
        error
        for error in errors
        if "Missing label file" in error or "Label directory not found" in error
    ]
    blocking_errors = [error for error in errors if error not in ignored_errors]
    if blocking_errors:
        raise ValueError(
            "Label validation failed: " + "; ".join(blocking_errors[:3])
        )
    if ignored_errors and not options["allow_unlabeled"]:
        raise ValueError(
            f"Label validation failed: {len(ignored_errors)} images have no label file. "
            "Annotate them first, or pass --allow-unlabeled only for explicit background negatives."
        )
    split_summary = {
        split: {
            key: value
            for key, value in split_report.items()
            if key in ("images", "label_files", "boxes", "empty_label_files")
        }
        for split, split_report in report["splits"].items()
    }
    options["label_validation"] = {
        "valid": not blocking_errors,
        "allow_unlabeled": bool(options["allow_unlabeled"]),
        "ignored_missing_entries": len(ignored_errors) if options["allow_unlabeled"] else 0,
        "splits": split_summary,
    }


def write_run_metadata(options: dict[str, object]) -> dict[str, str]:
    logs_dir = PROJECT_ROOT / "logs"
    logs_dir.mkdir(exist_ok=True)
    versions = collect_versions()
    metadata = {
        "command": [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
        "working_directory": str(Path.cwd()),
        "options": options,
        "versions": versions,
    }
    (logs_dir / f"train_{options['name']}_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    command_text = " ".join(
        [f'"{Path(sys.executable).resolve()}"', str(Path(__file__).resolve()), *sys.argv[1:]]
    )
    (logs_dir / f"train_{options['name']}_command.txt").write_text(
        command_text + "\n",
        encoding="utf-8",
    )
    return versions


def run_training(options: dict[str, object]) -> None:
    os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / "config"))
    from ultralytics import YOLO

    train_options = {
        key: options[key]
        for key in (
            "data",
            "epochs",
            "fraction",
            "imgsz",
            "batch",
            "device",
            "workers",
            "seed",
            "patience",
            "optimizer",
            "lr0",
            "freeze",
            "project",
            "name",
        )
    }
    original_cwd = Path.cwd()
    os.chdir(str(options["dataset_root"]))
    try:
        model = YOLO(str(options["model"]))
        model.train(
            **train_options,
            deterministic=True,
            pretrained=True,
            single_cls=True,
            plots=True,
            verbose=True,
        )
    finally:
        os.chdir(original_cwd)


def main() -> int:
    multiprocessing.freeze_support()
    args = parse_args()
    try:
        options = build_options(args)
    except (FileNotFoundError, ValueError, yaml.YAMLError) as error:
        print(str(error), file=sys.stderr)
        return 2
    try:
        validate_training_labels(options)
    except (FileNotFoundError, ValueError, yaml.YAMLError) as error:
        print(str(error), file=sys.stderr)
        return 2

    if args.dry_run:
        print(json.dumps(options, ensure_ascii=False, indent=2))
        return 0

    versions = write_run_metadata(options)
    print(f"Training: {options['model']} -> {options['name']}")
    print(f"CUDA: {versions['cuda_available']} | GPU: {versions['gpu']}")
    try:
        run_training(options)
    except Exception:
        logs_dir = PROJECT_ROOT / "logs"
        logs_dir.mkdir(exist_ok=True)
        error_path = logs_dir / f"train_{options['name']}_error.log"
        error_path.write_text(traceback.format_exc(), encoding="utf-8")
        print(f"Training failed. Error log: {error_path}", file=sys.stderr)
        return 1

    output_dir = Path(str(options["project"])) / str(options["name"])
    print(f"Training complete: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
