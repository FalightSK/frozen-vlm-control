import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/analysis/plot_aloha_component_command_swap.py"
SPEC = importlib.util.spec_from_file_location("aloha_component_command_swap_plot", SCRIPT)
plot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plot)


class ComponentCommandSwapPlotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest, branches, cls.actions, cls.parity = plot.verify_run()
        cls.case_results = plot.build_case_results(branches)
        cls.direction_summary = plot.summarize_directions(cls.case_results)
        cls.overlap = plot.summarize_rescue_overlap(cls.case_results)

    def test_run_and_replay_parity_are_pinned(self):
        self.assertEqual(len(self.case_results), 29 * 3)
        self.assertEqual(len(self.parity), 116)
        self.assertTrue(all(row["pass"] == "True" for row in self.parity))
        self.assertEqual(len(self.actions), 232 * 24)

    def test_both_recipient_directions_match_factor_summary(self):
        plot.validate_factor_summary(self.direction_summary, self.manifest["factor_effect_summary"])
        by_factor = {row["branch_factor"]: row for row in self.manifest["factor_effect_summary"]}
        self.assertEqual((by_factor["arm_only"]["local_loser_rescued_n"],
                          by_factor["arm_only"]["local_winner_lost_n"],
                          by_factor["arm_only"]["reciprocal_transfer_n"]), (16, 8, 4))
        self.assertEqual((by_factor["gripper_only"]["local_loser_rescued_n"],
                          by_factor["gripper_only"]["local_winner_lost_n"],
                          by_factor["gripper_only"]["reciprocal_transfer_n"]), (21, 13, 9))

    def test_joint_rescue_overlap_partitions_each_local_winner_group(self):
        by = {(row["local_native_winner_group"], row["rescue_pattern"]): row["case_n"]
              for row in self.overlap}
        self.assertEqual([by[("GR00T only", key)] for key in
                          ("arm_only", "gripper_only", "both_components", "neither_component_full_swap_rescues")],
                         [2, 6, 8, 4])
        self.assertEqual([by[("Qwen only", key)] for key in
                          ("arm_only", "gripper_only", "both_components", "neither_component_full_swap_rescues")],
                         [2, 3, 4, 0])


if __name__ == "__main__":
    unittest.main()
