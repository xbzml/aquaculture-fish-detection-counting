from __future__ import annotations

import json
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT_ROOT / "models" / "final_video_model.json"


class ModelManifestTests(unittest.TestCase):
    def test_counting_evaluation_records_id_switch_review_and_sample_limit(self) -> None:
        payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
        evaluation = payload["counting_evaluation"]

        review = evaluation["manual_id_switch_review"]
        self.assertEqual(review["status"], "completed_manual_qualitative_review")
        self.assertEqual(review["pond_obvious_id_switches"], 6)
        self.assertEqual(review["trout_obvious_id_switches"], 9)
        self.assertIn("not", review["limitations"].lower())

        caution = evaluation["statistical_caution"]
        self.assertEqual(caution["sample_points"], 6)
        self.assertTrue(caution["sample_size_limited"])
        self.assertEqual(
            caution["claim_scope"],
            "descriptive_only_for_sampled_time_points",
        )


if __name__ == "__main__":
    unittest.main()
