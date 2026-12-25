from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import check_environment


class CheckEnvironmentTests(unittest.TestCase):
    def test_report_succeeds_without_cuda_or_optional_assets(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            with patch.object(
                check_environment.torch.cuda,
                "is_available",
                return_value=False,
            ):
                report = check_environment.collect_report(Path(temporary_dir))

        self.assertFalse(report["cuda_available"])
        self.assertEqual(report["compute_device"], "cpu")
        self.assertEqual(report["gpu_name"], "CPU only")
        self.assertIsInstance(report["compute_operation"], float)
        self.assertEqual(report["inference_smoke_test"]["status"], "skipped")
        self.assertIn("optional", report["inference_smoke_test"]["reason"].lower())


if __name__ == "__main__":
    unittest.main()
