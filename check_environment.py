from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
TORCH_LIB = PROJECT_ROOT / ".venv" / "Lib" / "site-packages" / "torch" / "lib"
if TORCH_LIB.exists():
    os.add_dll_directory(str(TORCH_LIB))
    os.environ["PATH"] = str(TORCH_LIB) + os.pathsep + os.environ["PATH"]

os.environ["YOLO_CONFIG_DIR"] = str(PROJECT_ROOT / "config")

import cv2
import lap
import pandas
import torch
import ultralytics
import yaml
from PySide6 import QtCore, QtMultimedia, QtWidgets


DEFAULT_DATA_YAML = (
    PROJECT_ROOT
    / "data"
    / "LILA_Community_Fish"
    / "dataset"
    / "data.yaml"
)
DEFAULT_MODEL = PROJECT_ROOT / "models" / "yolov8n.pt"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Check Python dependencies and compute availability. "
            "Optional dataset/model inference smoke testing is skipped when assets are absent."
        )
    )
    parser.add_argument("--data", default="", help="Optional YOLO data.yaml path.")
    parser.add_argument("--model", default="", help="Optional YOLO weight path.")
    parser.add_argument(
        "--report-dir",
        default="",
        help="Directory for environment_report.json; defaults to project logs/.",
    )
    parser.add_argument(
        "--require-inference",
        action="store_true",
        help="Fail when optional model/data assets are missing or inference cannot run.",
    )
    return parser.parse_args(argv)


def _optional_existing_path(value: str, default: Path) -> Path | None:
    if value.strip():
        candidate = Path(value).expanduser()
        candidate = (
            candidate.resolve()
            if candidate.is_absolute()
            else (PROJECT_ROOT / candidate).resolve()
        )
        return candidate
    return default.resolve() if default.is_file() else None


def _collect_inference_smoke_test(
    data_yaml: Path | None,
    weights_path: Path | None,
    use_cuda: bool,
    require_inference: bool,
) -> dict[str, object]:
    if data_yaml is None or not data_yaml.is_file():
        reason = "Optional dataset YAML was not provided or does not exist."
        if require_inference:
            raise FileNotFoundError(reason)
        return {"status": "skipped", "reason": reason}
    if weights_path is None or not weights_path.is_file():
        reason = "Optional YOLO model weight was not provided or does not exist."
        if require_inference:
            raise FileNotFoundError(reason)
        return {"status": "skipped", "reason": reason}

    config = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("data.yaml must contain a YAML mapping")

    raw_root = Path(str(config.get("path", ".")))
    dataset_root = (
        raw_root.resolve()
        if raw_root.is_absolute()
        else (data_yaml.parent / raw_root).resolve()
    )
    raw_val = config.get("val")
    raw_val_paths = raw_val if isinstance(raw_val, list) else [raw_val] if raw_val else []
    image_extensions = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
    val_images: list[Path] = []
    for raw_path in raw_val_paths:
        val_dir = Path(str(raw_path))
        if not val_dir.is_absolute():
            val_dir = dataset_root / val_dir
        if val_dir.is_dir():
            val_images.extend(
                sorted(
                    path
                    for path in val_dir.iterdir()
                    if path.is_file() and path.suffix.lower() in image_extensions
                )
            )
    if not val_images:
        reason = "Optional dataset has no validation images for the inference smoke test."
        if require_inference:
            raise FileNotFoundError(reason)
        return {"status": "skipped", "reason": reason}

    yolo = ultralytics.YOLO(str(weights_path))
    inference = yolo.predict(
        source=str(val_images[0]),
        device=0 if use_cuda else "cpu",
        imgsz=640,
        verbose=False,
    )
    return {
        "status": "completed",
        "image": str(val_images[0]),
        "input_shape": list(inference[0].orig_shape),
        "result_count": len(inference),
    }


def collect_report(
    project_root: Path,
    data_yaml: Path | None = None,
    weights_path: Path | None = None,
    require_inference: bool = False,
) -> dict[str, object]:
    project_root = Path(project_root).resolve()
    cuda_available = bool(torch.cuda.is_available())
    compute_device = "cuda:0" if cuda_available else "cpu"
    device = torch.device(compute_device)

    if cuda_available:
        matrix = torch.rand(1024, 1024, device=device)
        product = matrix @ matrix
        torch.cuda.synchronize()
        properties = torch.cuda.get_device_properties(0)
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory_mib = round(properties.total_memory / 1024**2)
        gpu_capability = list(torch.cuda.get_device_capability(0))
    else:
        matrix = torch.rand(128, 128, dtype=torch.float32)
        product = matrix @ matrix
        gpu_name = "CPU only"
        gpu_memory_mib = None
        gpu_capability = None

    dataset_names = None
    if data_yaml is not None and data_yaml.is_file():
        config = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
        if isinstance(config, dict):
            dataset_names = config.get("names")

    return {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": cuda_available,
        "compute_device": compute_device,
        "gpu_name": gpu_name,
        "gpu_memory_mib": gpu_memory_mib,
        "gpu_capability": gpu_capability,
        "compute_operation": round(float(product[0, 0].item()), 6),
        "ultralytics": ultralytics.__version__,
        "opencv": cv2.__version__,
        "pandas": pandas.__version__,
        "pyside6": __import__("PySide6").__version__,
        "qt": QtCore.__version__,
        "qt_widgets": QtWidgets is not None,
        "qt_multimedia": QtMultimedia is not None,
        "lap_available": lap is not None,
        "project_root": str(project_root),
        "dataset_yaml": str(data_yaml) if data_yaml is not None else None,
        "dataset_names": dataset_names,
        "model_weight": str(weights_path) if weights_path is not None else None,
        "inference_smoke_test": _collect_inference_smoke_test(
            data_yaml,
            weights_path,
            cuda_available,
            require_inference,
        ),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_yaml = _optional_existing_path(args.data, DEFAULT_DATA_YAML)
    weights_path = _optional_existing_path(args.model, DEFAULT_MODEL)
    report = collect_report(
        PROJECT_ROOT,
        data_yaml=data_yaml,
        weights_path=weights_path,
        require_inference=args.require_inference,
    )

    logs_dir = (
        Path(args.report_dir).expanduser().resolve()
        if args.report_dir
        else PROJECT_ROOT / "logs"
    )
    logs_dir.mkdir(parents=True, exist_ok=True)
    report_path = logs_dir / "environment_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nEnvironment check passed. Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
