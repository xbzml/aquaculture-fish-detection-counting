from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FROZEN_MODEL = PROJECT_ROOT / "models" / "best_video_adapted.pt"
MODEL_MANIFEST = PROJECT_ROOT / "models" / "final_video_model.json"


@unittest.skipUnless(
    FROZEN_MODEL.is_file(),
    "frozen model weight is an optional local asset and is not committed",
)
class OptionalFrozenModelIntegrityTests(unittest.TestCase):
    def test_frozen_model_sha256_matches_manifest(self) -> None:
        manifest = json.loads(MODEL_MANIFEST.read_text(encoding="utf-8"))
        digest = hashlib.sha256(FROZEN_MODEL.read_bytes()).hexdigest()
        self.assertEqual(digest.upper(), manifest["sha256"].upper())


if __name__ == "__main__":
    unittest.main()
