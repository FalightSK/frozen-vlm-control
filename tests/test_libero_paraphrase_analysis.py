import unittest

from scripts.analysis.summarize_libero_paraphrases import (
    aggregate,
    category,
    validate_common_reset_provenance,
)


class ParaphrasePairAnalysisTest(unittest.TestCase):
    def test_all_four_paired_outcomes(self):
        self.assertEqual(category(True, True), "both_success")
        self.assertEqual(category(True, False), "canonical_only")
        self.assertEqual(category(False, True), "near_only")
        self.assertEqual(category(False, False), "both_fail")

    def test_near_minus_canonical_is_net_of_paired_gains_and_drops(self):
        rows = [
            {"model": "GR00T", "canonical_success": True, "near_success": False,
             "canonical_replay_agrees": True, "paired_outcome": category(True, False)},
            {"model": "GR00T", "canonical_success": False, "near_success": True,
             "canonical_replay_agrees": True, "paired_outcome": category(False, True)},
            {"model": "GR00T", "canonical_success": True, "near_success": True,
             "canonical_replay_agrees": True, "paired_outcome": category(True, True)},
        ]
        result = aggregate(rows, ("model",))[0]
        self.assertEqual(result["canonical_only"], 1)
        self.assertEqual(result["near_only"], 1)
        self.assertEqual(result["near_minus_canonical_n"], 0)
        self.assertEqual(result["canonical_replay_agree_n"], 3)

    def test_reset_hashes_match_across_six_heads_and_both_prompts(self):
        rows = [
            {"model": model, "seed": seed, "task": 0, "start": 14,
             "condition": condition, "state_hash": "state", "view_hashes": ["agent", "wrist"],
             "environment_seed": 14, "sampling_seed": 100 + seed}
            for model in ("GR00T", "Qwen")
            for seed in (3, 4, 5)
            for condition in ("canonical", "near")
        ]
        validate_common_reset_provenance(rows)
        rows[-1]["view_hashes"] = ["agent", "wrong-wrist"]
        with self.assertRaisesRegex(ValueError, "view_hashes"):
            validate_common_reset_provenance(rows)


if __name__ == "__main__":
    unittest.main()
