import unittest

from scripts.analysis.run_libero_goal_crossover import compare_action_traces, outcome_from_trace


def trace(canonical: bool, alternate: bool, stage3_schema: bool = False):
    row = {"canonical": {"met": canonical}}
    if stage3_schema:
        row["requested"] = {"met": alternate}
    else:
        row["alternate"] = {"met": alternate}
    return [row]


class GoalCrossoverOutcomeTest(unittest.TestCase):
    def test_current_schema_covers_all_first_goal_categories(self):
        self.assertEqual(outcome_from_trace(trace(True, False), "canonical"), "requested_first")
        self.assertEqual(outcome_from_trace(trace(False, True), "canonical"), "other_first")
        self.assertEqual(outcome_from_trace(trace(True, True), "canonical"), "both_same_step")
        self.assertEqual(outcome_from_trace(trace(False, False), "canonical"), "neither_by_horizon")

    def test_archived_stage3_schema_reverses_roles_under_swap(self):
        self.assertEqual(outcome_from_trace(trace(False, True, True), "swapped"), "requested_first")
        self.assertEqual(outcome_from_trace(trace(True, False, True), "swapped"), "other_first")

    def test_action_comparison_detects_length_and_vector_change(self):
        archived = [{"action": [0.0, 1.0]}, {"action": [0.5, -0.5]}]
        identical = [{"step": 0, "action": None}, *archived]
        result = compare_action_traces(archived, identical)
        self.assertTrue(result["same_actions"])
        self.assertEqual(result["max_abs_action_difference_on_overlap"], 0.0)
        changed = [{"action": [0.0, 1.0]}, {"action": [0.5, 0.0]}]
        result = compare_action_traces(archived, changed)
        self.assertFalse(result["same_actions"])
        self.assertEqual(result["max_abs_action_difference_on_overlap"], 0.5)


if __name__ == "__main__":
    unittest.main()
