"""Regression checks for ALOHA pickup timing and paired command interventions."""
import unittest

import numpy as np

from scripts.analysis import audit_aloha_full_horizon_560 as horizon
from scripts.analysis import plot_aloha_component_command_swap as plot
from scripts.analysis import run_aloha_component_command_swap as swap
from scripts.analysis import run_aloha_equal_pickup_time as equal_time


class PickupTimingTests(unittest.TestCase):
    def test_equal_window_distinguishes_success_timeout_and_censoring(self):
        for args, expected in (
            ((17, 17, 160), "R4_within_window"),
            ((161, 160, 160), "no_R4_full_window"),
            ((None, 159, 160), "censored_before_window_end"),
            ((None, 160, 160), "no_R4_full_window"),
        ):
            with self.subTest(args=args):
                self.assertEqual(equal_time.equal_window_outcome(*args), expected)

    def test_pair_keeps_incomplete_controls_separate(self):
        for result, expected in (
            ("R4_within_window", "GR00T only"),
            ("censored_before_window_end", "Censored pair"),
            ("replay_failed_unverified", "Unverified pair"),
        ):
            with self.subTest(result=result):
                self.assertEqual(equal_time.pair_outcome(result, "no_R4_full_window"), expected)

    def test_contact_boundary_and_s10_timing(self):
        self.assertEqual(horizon.classify_loser_contact(None, None), "No donor contact by 560")
        self.assertEqual(horizon.classify_loser_contact(400, None), "Donor contact by 400; no S10 by 560")
        self.assertEqual(horizon.classify_loser_contact(401, None), "First donor contact after 400; no S10 by 560")
        self.assertEqual(horizon.contact_to_s10_actions(100, 100), 1)
        self.assertEqual(horizon.contact_to_s10_actions(100, 109), 10)
        self.assertEqual(horizon.actions_after_s10(400), 160)
        self.assertEqual(horizon.actions_after_s10(560), 0)
        horizon.validate_archived_s10_onset(214, 223)
        horizon.validate_r4_follows_s10(220, 367)

    def test_invalid_event_sequences_are_rejected(self):
        for function, args in (
            (horizon.classify_loser_contact, (40, 50)),
            (horizon.classify_loser_contact, (561, None)),
            (horizon.contact_to_s10_actions, (110, 109)),
            (horizon.actions_after_s10, (0,)),
            (horizon.validate_archived_s10_onset, (214, 214)),
            (horizon.validate_archived_s10_onset, (None, 10)),
            (horizon.validate_r4_follows_s10, (None, 367)),
            (horizon.validate_r4_follows_s10, (367, 367)),
        ):
            with self.subTest(function=function.__name__, args=args), self.assertRaises(ValueError):
                function(*args)

    def test_pair_classification_preserves_both_directions(self):
        for gr, qwen, exactly_one, result in (
            (1, 1, False, "both R4"),
            (1, None, True, "GR00T-only R4"),
            (None, 1, True, "Qwen-only R4"),
            (None, None, False, "neither R4"),
        ):
            with self.subTest(gr=gr, qwen=qwen):
                self.assertEqual(horizon.exactly_one_s10(gr, qwen), exactly_one)
                self.assertEqual(horizon.r4_outcome(gr, qwen), result)


class CommandSwapTests(unittest.TestCase):
    def test_swap_replaces_only_selected_commands_and_preserves_suffix(self):
        recipient = np.zeros((16, 14), dtype=np.float32)
        donor = np.ones_like(recipient)
        suffix = np.full_like(recipient, 2)
        for factor, channels in (("arm_only", slice(7, 13)), ("gripper_only", slice(13, 14))):
            with self.subTest(factor=factor):
                expected = recipient[:8].copy()
                expected[:, channels] = donor[:8, channels]
                np.testing.assert_array_equal(
                    swap.branch_actions(recipient, donor, suffix, factor),
                    np.concatenate((expected, suffix)),
                )

    def test_local_winner_requires_disagreement(self):
        success = {"primary_s10_status": "attained"}
        failure = {"primary_s10_status": "not_attained_in_24_actions"}
        self.assertEqual(swap.local_winner_group({"GR00T": success, "Qwen": failure})[0], "GR00T")
        self.assertEqual(swap.local_winner_group({"GR00T": failure, "Qwen": success})[0], "Qwen")
        with self.assertRaises(ValueError):
            swap.local_winner_group({"GR00T": success, "Qwen": success})

    def test_csv_summary_accepts_empty_nullable_event(self):
        self.assertEqual(swap.compare_summary(
            {"first_exact_R4_step_1based": None, "max_cube_bottom_clearance_observed_m": 0.0},
            {"first_exact_R4_step_1based": "", "max_cube_bottom_clearance_observed_m": "0.0"},
        ), [])

    def test_published_command_swap_reconciles_with_its_manifest(self):
        manifest, branches, _, _ = plot.verify_run()
        case_results = plot.build_case_results(branches)
        plot.validate_factor_summary(plot.summarize_directions(case_results), manifest["factor_effect_summary"])
        self.assertEqual(sum(row["case_n"] for row in plot.summarize_rescue_overlap(case_results)),
                         manifest["seed_reset_case_count"])
