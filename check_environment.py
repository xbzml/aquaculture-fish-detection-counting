from __future__ import annotations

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


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    device = torch.device("cuda:0")
    matrix = torch.rand(1024, 1024, device=device)
    product = matrix @ matrix
    torch.cuda.synchronize()

    properties = torch.cuda.get_device_properties(0)
    data_yaml = (
        PROJECT_ROOT.parent
        / "实验数据"
        / "LILA_Community_Fish"
        / "dataset"
        / "data.yaml"
    )
    dataset_config = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    weights_path = PROJECT_ROOT / "models" / "yolov8n.pt"
    val_images = sorted((data_yaml.parent / "images" / "val").glob("*.jpg"))
    if not weights_path.is_file():
        raise FileNotFoundError(f"YOLO weights are missing: {weights_path}")
    if not val_images:
        raise FileNotFoundError("No validation images found for the inference smoke test")

    yolo = ultralytics.YOLO(str(weights_path))
    inference = yolo.predict(
        source=str(val_images[0]),
        device=0,
        imgsz=640,
        verbose=False,
    )

    report = {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_memory_mib": round(properties.total_memory / 1024**2),
        "gpu_capability": list(torch.cuda.get_device_capability(0)),
        "cuda_operation": round(float(product[0, 0]), 3),
        "ultralytics": ultralytics.__version__,
        "opencv": cv2.__version__,
        "pandas": pandas.__version__,
        "pyside6": __import__("PySide6").__version__,
        "qt": QtCore.__version__,
        "qt_widgets": QtWidgets is not None,
        "qt_multimedia": QtMultimedia is not None,
        "lap_available": lap is not None,
        "dataset_yaml": str(data_yaml),
        "dataset_names": dataset_config["names"],
        "model_weight": str(weights_path),
        "inference_smoke_test": {
            "image": str(val_images[0]),
            "input_shape": list(inference[0].orig_shape),
            "result_count": len(inference),
        },
    }

    logs_dir = PROJECT_ROOT / "logs"
    logs_dir.mkdir(exist_ok=True)
    report_path = logs_dir / "environment_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nEnvironment check passed. Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
