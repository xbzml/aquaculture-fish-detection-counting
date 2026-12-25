from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "video_domain_dataset"
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate YOLO detection labels before training or evaluation."
    )
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument(
        "--split",
        action="append",
        choices=("train", "val", "test"),
        default=[],
    )
    parser.add_argument("--output", default="")
    return parser.parse_args()


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def resolve_split_paths(
    data_path: Path,
    config: dict[str, object],
    dataset_root: Path,
    split: str,
) -> list[Path]:
    raw_value = config.get(split)
    if not raw_value:
        raise ValueError(f"data.yaml is missing required split: {split}")
    values = raw_value if isinstance(raw_value, list) else [raw_value]
    paths = []
    for value in values:
        path = Path(str(value))
        if not path.is_absolute():
            path = dataset_root / path
        paths.append(path.resolve())
    return paths


def label_directory(image_directory: Path) -> Path:
    parts = list(image_directory.parts)
    if "images" not in parts:
        raise ValueError(
            f"Image directory must contain an 'images' path component: {image_directory}"
        )
    index = len(parts) - 1 - parts[::-1].index("images")
    parts[index] = "labels"
    return Path(*parts)


def parse_label_file(
    path: Path,
    class_count: int,
) -> tuple[int, list[str]]:
    errors: list[str] = []
    boxes = 0
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line:
            continue
        values = line.split()
        if len(values) != 5:
            errors.append(f"{path}:{line_number}: expected 5 values, found {len(values)}")
            continue
        try:
            class_id = int(values[0])
            x_center, y_center, width, height = map(float, values[1:])
        except ValueError:
            errors.append(f"{path}:{line_number}: values must be numeric")
            continue
        if not 0 <= class_id < class_count:
            errors.append(f"{path}:{line_number}: class id {class_id} is out of range")
        if not (
            0 <= x_center <= 1
            and 0 <= y_center <= 1
            and 0 < width <= 1
            and 0 < height <= 1
        ):
            errors.append(f"{path}:{line_number}: coordinates must be normalized")
        tolerance = 1e-6
        if not (
            x_center - width / 2 >= -tolerance
            and x_center + width / 2 <= 1 + tolerance
            and y_center - height / 2 >= -tolerance
            and y_center + height / 2 <= 1 + tolerance
        ):
            errors.append(f"{path}:{line_number}: box extends outside the image")
        boxes += 1
    return boxes, errors


def validate_data_file(data_path: Path, splits: list[str]) -> dict[str, object]:
    if not data_path.is_file():
        raise FileNotFoundError(f"Data config not found: {data_path}")
    config = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("data.yaml must contain a YAML mapping")
    names = config.get("names")
    class_count = len(names) if isinstance(names, (dict, list)) else 0
    if class_count < 1:
        raise ValueError("data.yaml must define at least one class name")
    raw_root = Path(str(config.get("path", ".")))
    dataset_root = (
        raw_root.resolve()
        if raw_root.is_absolute()
        else (data_path.parent / raw_root).resolve()
    )

    report: dict[str, object] = {
        "dataset": str(data_path.parent),
        "data_yaml": str(data_path),
        "splits": {},
    }
    all_errors: list[str] = []
    for split in splits:
        split_report = {
            "image_directories": [],
            "images": 0,
            "label_files": 0,
            "boxes": 0,
            "empty_label_files": 0,
            "errors": [],
        }
        errors: list[str] = []
        try:
            image_dirs = resolve_split_paths(data_path, config, dataset_root, split)
        except ValueError as error:
            errors.append(str(error))
            split_report["errors"] = errors
            report["splits"][split] = split_report
            all_errors.extend(f"{split}: {error}" for error in errors)
            continue
        split_report["image_directories"] = [str(path) for path in image_dirs]
        for image_dir in image_dirs:
            if not image_dir.is_dir():
                errors.append(f"Split directory not found: {image_dir}")
                continue
            label_dir = label_directory(image_dir)
            if not label_dir.is_dir():
                errors.append(f"Label directory not found: {label_dir}")
                continue
            images = sorted(
                path
                for path in image_dir.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
            split_report["images"] += len(images)
            expected_labels = {image.with_suffix(".txt").name for image in images}
            for image in images:
                label_path = label_dir / image.with_suffix(".txt").name
                if not label_path.is_file():
                    errors.append(f"Missing label file: {label_path}")
                    continue
                boxes, label_errors = parse_label_file(label_path, class_count)
                split_report["label_files"] += 1
                split_report["boxes"] += boxes
                if boxes == 0:
                    split_report["empty_label_files"] += 1
                errors.extend(label_errors)
            for label_path in label_dir.glob("*.txt"):
                if label_path.name not in expected_labels:
                    errors.append(f"Label without matching image: {label_path}")
        split_report["errors"] = errors
        report["splits"][split] = split_report
        all_errors.extend(f"{split}: {error}" for error in errors)
    report["valid"] = not all_errors
    report["errors"] = all_errors
    return report


def validate(dataset_dir: Path, splits: list[str]) -> dict[str, object]:
    return validate_data_file(dataset_dir / "data.yaml", splits)


def main() -> int:
    args = parse_args()
    dataset_dir = resolve_path(args.dataset)
    splits = args.split or ["train", "val", "test"]
    try:
        report = validate(dataset_dir, splits)
    except (FileNotFoundError, ValueError, yaml.YAMLError) as error:
        print(str(error), file=sys.stderr)
        return 2
    output_path = (
        resolve_path(args.output)
        if args.output
        else dataset_dir / "validation_report.json"
    )
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Label validation {'passed' if report['valid'] else 'failed'}: {output_path}")
    if not report["valid"]:
        for error in report["errors"][:20]:
            print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
