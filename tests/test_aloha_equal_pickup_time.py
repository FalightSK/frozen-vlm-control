import importlib.util
from pathlib import Path
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "run_aloha_equal_pickup_time.py"
spec = importlib.util.spec_from_file_location("aloha_equal_pickup_time", SCRIPT)
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


class EqualPickupWindowTests(unittest.TestCase):
    def test_r4_within_window_counts_even_if_episode_ends_early(self):
        self.assertEqual(analysis.equal_window_outcome(17, 17, 160), "R4_within_window")

    def test_r4_after_window_is_not_a_window_success(self):
        self.assertEqual(analysis.equal_window_outcome(161, 160, 160), "no_R4_full_window")

    def test_non_r4_requires_complete_window(self):
        self.assertEqual(analysis.equal_window_outcome(None, 159, 160),
                         "censored_before_window_end")
        self.assertEqual(analysis.equal_window_outcome(None, 160, 160), "no_R4_full_window")

    def test_pair_outcome_keeps_censored_and_unverified_separate(self):
        self.assertEqual(analysis.pair_outcome("R4_within_window", "no_R4_full_window"),
                         "GR00T only")
        self.assertEqual(analysis.pair_outcome("censored_before_window_end", "no_R4_full_window"),
                         "Censored pair")
        self.assertEqual(analysis.pair_outcome("replay_failed_unverified", "no_R4_full_window"),
                         "Unverified pair")


if __name__ == "__main__":
    unittest.main()
