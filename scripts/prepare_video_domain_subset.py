from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = PROJECT_ROOT / "data" / "video_domain_dataset"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "video_domain_curated"
SCENES = ("pond", "trout")
SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the curated pond/trout video-domain dataset. "
            "Salmon frames are excluded from training, validation, and testing."
        )
    )
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete an existing output directory, including any annotations.",
    )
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


def load_source_manifest(source_dir: Path) -> dict[str, object]:
    manifest_path = source_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Source manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frames = manifest.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"Source manifest has no frames: {manifest_path}")
    return manifest


def build_selection(
    frames: list[dict[str, object]],
) -> dict[tuple[str, str], list[dict[str, object]]]:
    selection: dict[tuple[str, str], list[dict[str, object]]] = {}
    for scene in SCENES:
        for split in SPLITS:
            entries = [
                frame
                for frame in frames
                if frame.get("video") == scene and frame.get("split") == split
            ]
            if not entries:
                raise ValueError(f"Source manifest has no {scene}/{split} frames")
            selection[(scene, split)] = sorted(
                entries,
                key=lambda item: int(item["source_frame"]),
            )
    return selection


def write_yaml(path: Path, value: dict[str, object]) -> None:
    path.write_text(
        yaml.safe_dump(value, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def dataset_config() -> dict[str, object]:
    return {
        "path": ".",
        "train": [f"images/train/{scene}" for scene in SCENES],
        "val": [f"images/val/{scene}" for scene in SCENES],
        "test": [f"images/test/{scene}" for scene in SCENES],
        "names": {0: "fish"},
    }


def scene_config(scene: str, split: str) -> dict[str, object]:
    config: dict[str, object] = {
        "path": ".",
        "train": f"images/train/{scene}",
        "val": f"images/val/{scene}",
        "names": {0: "fish"},
    }
    if split == "test":
        config["test"] = f"images/test/{scene}"
    return config


def write_labeling_guide(output_dir: Path, counts: dict[str, dict[str, int]]) -> None:
    lines = [
        "# 视频域 curated 数据集（仅池塘、虹鳟）",
        "",
        "本目录只生成池塘和虹鳟图像；鲑鱼帧已排除，不参与训练、验证或测试。",
        "新生成的 `labels/` 为空，需要人工填写 YOLO 格式 `.txt`；不要使用模型伪标签代替人工真值。",
        "",
        "| 场景 | train | val | test |",
        "| --- | ---: | ---: | ---: |",
    ]
    for scene in SCENES:
        lines.append(
            f"| {scene} | {counts[scene]['train']} | "
            f"{counts[scene]['val']} | {counts[scene]['test']} |"
        )
    lines.extend(
        [
            "",
            "标注规范：",
            "",
            "- 类别 ID 为 `0`，类别名为 `fish`。",
            "- 每条可辨认鱼一个矩形框；部分遮挡但可辨认时照常标注。",
            "- 画面边缘只露局部、无法判断为一条鱼时不标。",
            "- 不标水面反光、阴影、落叶、石块和植物纹理。",
            "- 无法分辨个体的密集鱼群不能用一个大框代表整群。",
            "- 标注完成后运行标签校验；留出测试集只在模型和参数冻结后标注和运行一次。",
            "",
            "标签校验：",
            "",
            "```powershell",
            ".\\python.cmd .\\scripts\\validate_yolo_labels.py "
            f"--dataset {output_dir} --split train --split val",
            "```",
            "",
            "只有输出 `Label validation passed` 才能开始训练或正式评估。",
            "",
        ]
    )
    (output_dir / "LABELING_REQUIRED.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def prepare(args: argparse.Namespace) -> Path:
    source_dir = resolve_path(args.source)
    output_dir = resolve_path(args.output)
    if source_dir == output_dir:
        raise ValueError("Source and output directories must be different")
    source_manifest = load_source_manifest(source_dir)
    frames = list(source_manifest["frames"])
    selection = build_selection(frames)

    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output directory already exists: {output_dir}. "
                "Use --overwrite only if you intend to delete existing annotations."
            )
        if not output_dir.is_dir():
            raise FileExistsError(f"Output path is not a directory: {output_dir}")
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True)
    for split in SPLITS:
        for scene in SCENES:
            (output_dir / "images" / split / scene).mkdir(parents=True)
            (output_dir / "labels" / split / scene).mkdir(parents=True)

    records: list[dict[str, object]] = []
    for split in SPLITS:
        for scene in SCENES:
            for frame in selection[(scene, split)]:
                source_path = source_dir / str(frame["file"])
                if not source_path.is_file():
                    raise FileNotFoundError(f"Source image not found: {source_path}")
                output_path = (
                    output_dir
                    / "images"
                    / split
                    / scene
                    / source_path.name
                )
                shutil.copy2(source_path, output_path)
                records.append(
                    {
                        "scene": scene,
                        "split": split,
                        "source_frame": int(frame["source_frame"]),
                        "source_file": str(frame["file"]),
                        "file": str(output_path.relative_to(output_dir)),
                        "crop": None,
                        "sha256": sha256_file(output_path),
                    }
                )

    counts = {
        scene: {
            split: sum(
                1
                for record in records
                if record["scene"] == scene and record["split"] == split
            )
            for split in SPLITS
        }
        for scene in SCENES
    }
    write_yaml(output_dir / "data.yaml", dataset_config())
    for scene in SCENES:
        for split in ("val", "test"):
            write_yaml(
                output_dir / f"data_{scene}_{split}.yaml",
                scene_config(scene, split),
            )

    manifest = {
        "schema_version": 1,
        "created_at": datetime.now().astimezone().isoformat(),
        "source_dataset": str(source_dir),
        "source_manifest": str(source_dir / "manifest.json"),
        "source_manifest_sha256": sha256_file(source_dir / "manifest.json"),
        "excluded_scenes": ["salmon"],
        "exclusion_reason": (
            "Salmon ROI frames are excluded because the dense school cannot be "
            "manually annotated at individual fish level; they are not used for "
            "training, validation, or testing."
        ),
        "counts": counts,
        "frames": records,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_labeling_guide(output_dir, counts)
    print(f"Curated video-domain dataset created: {output_dir}")
    print(json.dumps(counts, ensure_ascii=False, indent=2))
    return output_dir


def main() -> int:
    args = parse_args()
    try:
        prepare(args)
    except (
        FileExistsError,
        FileNotFoundError,
        RuntimeError,
        ValueError,
        yaml.YAMLError,
    ) as error:
        print(str(error), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
