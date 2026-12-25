from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "prepare_video_domain_subset.py"


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=PROJECT_ROOT,
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
    )


def write_image(path: Path, value: int = 127) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((64, 64, 3), value, dtype=np.uint8)
    success, encoded = cv2.imencode(".jpg", image)
    if not success:
        raise RuntimeError(f"Unable to encode test image: {path}")
    encoded.tofile(path)


def build_source(root: Path) -> Path:
    source = root / "source"
    counts = {
        "pond": {"train": 2, "val": 1, "test": 1},
        "trout": {"train": 2, "val": 1, "test": 1},
        "salmon": {"train": 4, "val": 2, "test": 2},
    }
    frames = []
    for scene, split_counts in counts.items():
        for split, count in split_counts.items():
            for index in range(count):
                relative = f"images/{split}/{scene}_{index:06d}.jpg"
                write_image(source / relative, value=40 + index)
                frames.append(
                    {
                        "video": scene,
                        "split": split,
                        "source_frame": index * 10,
                        "timestamp_seconds": index * 0.4,
                        "file": relative,
                    }
                )
    source.mkdir(parents=True, exist_ok=True)
    (source / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "videos": [],
                "frames": frames,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return source


class PrepareVideoDomainSubsetTests(unittest.TestCase):
    def test_builds_pond_trout_dataset_without_salmon(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source = build_source(root)
            output = root / "视频域数据集_curated"

            result = run_cli(
                "--source",
                str(source),
                "--output",
                str(output),
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            expected = {
                ("train", "pond"): 2,
                ("train", "trout"): 2,
                ("val", "pond"): 1,
                ("val", "trout"): 1,
                ("test", "pond"): 1,
                ("test", "trout"): 1,
            }
            for (split, scene), count in expected.items():
                self.assertEqual(
                    len(list((output / "images" / split / scene).glob("*.jpg"))),
                    count,
                )
                self.assertEqual(
                    len(list((output / "labels" / split / scene).glob("*.txt"))),
                    0,
                )

            for split in ("train", "val", "test"):
                self.assertFalse((output / "images" / split / "salmon").exists())
                self.assertFalse((output / "labels" / split / "salmon").exists())

            config = yaml.safe_load(
                (output / "data.yaml").read_text(encoding="utf-8")
            )
            self.assertEqual(config["path"], ".")
            self.assertEqual(config["train"], ["images/train/pond", "images/train/trout"])
            self.assertEqual(config["val"], ["images/val/pond", "images/val/trout"])
            self.assertEqual(config["test"], ["images/test/pond", "images/test/trout"])
            self.assertEqual(config["names"], {0: "fish"})
            pond_val = yaml.safe_load(
                (output / "data_pond_val.yaml").read_text(encoding="utf-8")
            )
            trout_test = yaml.safe_load(
                (output / "data_trout_test.yaml").read_text(encoding="utf-8")
            )
            self.assertEqual(pond_val["train"], "images/train/pond")
            self.assertEqual(pond_val["val"], "images/val/pond")
            self.assertEqual(trout_test["train"], "images/train/trout")
            self.assertEqual(trout_test["val"], "images/val/trout")
            self.assertEqual(trout_test["test"], "images/test/trout")
            self.assertFalse((output / "data_salmon_val.yaml").exists())
            self.assertFalse((output / "data_salmon_test.yaml").exists())
            guide = (output / "LABELING_REQUIRED.md").read_text(encoding="utf-8")
            self.assertIn("仅池塘、虹鳟", guide)
            self.assertIn("鲑鱼帧已排除", guide)

            manifest = json.loads(
                (output / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(len(manifest["frames"]), 8)
            self.assertNotIn("salmon_roi", manifest)
            self.assertEqual(manifest["excluded_scenes"], ["salmon"])
            self.assertNotIn("salmon", manifest["counts"])
            self.assertEqual(
                manifest["counts"]["pond"],
                {"train": 2, "val": 1, "test": 1},
            )

    def test_refuses_overwrite_without_flag(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source = build_source(root)
            output = root / "视频域数据集_curated"
            args = (
                "--source",
                str(source),
                "--output",
                str(output),
            )
            first = run_cli(*args)
            self.assertEqual(first.returncode, 0, first.stderr)

            second = run_cli(*args)
            self.assertEqual(second.returncode, 2)
            self.assertIn("already exists", second.stderr)

            rebuilt = run_cli(*args, "--overwrite")
            self.assertEqual(rebuilt.returncode, 0, rebuilt.stderr)


if __name__ == "__main__":
    unittest.main()
