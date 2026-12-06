from __future__ import annotations

import numpy as np
import pytest

from scripts.analysis.run_aloha_component_command_swap import (
    CHANNEL_NAMES,
    branch_actions,
    branch_prefix,
    compare_summary,
    local_winner_group,
)


def test_component_masks_only_replace_the_requested_arm_or_gripper() -> None:
    recipient = np.zeros((16, 14), dtype=np.float32)
    donor = np.ones((16, 14), dtype=np.float32)

    arm = branch_prefix(recipient, donor, "arm_only")
    gripper = branch_prefix(recipient, donor, "gripper_only")

    assert np.all(arm[:, 7:13] == 1)
    assert np.all(arm[:, :7] == 0)
    assert np.all(arm[:, 13] == 0)
    assert np.all(gripper[:, 13] == 1)
    assert np.all(gripper[:, :13] == 0)
    assert CHANNEL_NAMES[7:13] == tuple(f"right_joint_{i}" for i in range(1, 7))
    assert CHANNEL_NAMES[13] == "right_gripper"


def test_branch_keeps_exactly_the_same_saved_16_action_suffix() -> None:
    recipient = np.zeros((16, 14), dtype=np.float32)
    donor = np.ones((16, 14), dtype=np.float32)
    suffix = np.full((16, 14), 2, dtype=np.float32)

    result = branch_actions(recipient, donor, suffix, "gripper_only")

    assert result.shape == (24, 14)
    np.testing.assert_array_equal(result[:8, :13], recipient[:8, :13])
    np.testing.assert_array_equal(result[:8, 13], donor[:8, 13])
    np.testing.assert_array_equal(result[8:], suffix)


def test_local_winner_requires_one_native_s10_winner() -> None:
    assert local_winner_group({
        "GR00T": {"primary_s10_status": "attained"},
        "Qwen": {"primary_s10_status": "not_attained_in_24_actions"},
    }) == ("GR00T", "GR00T only")
    assert local_winner_group({
        "GR00T": {"primary_s10_status": "not_attained_in_24_actions"},
        "Qwen": {"primary_s10_status": "attained"},
    }) == ("Qwen", "Qwen only")
    with pytest.raises(ValueError):
        local_winner_group({
            "GR00T": {"primary_s10_status": "attained"},
            "Qwen": {"primary_s10_status": "attained"},
        })


def test_summary_parity_treats_csv_empty_as_nullable_none() -> None:
    assert compare_summary(
        {"first_exact_R4_step_1based": None, "max_cube_bottom_clearance_observed_m": 0.0},
        {"first_exact_R4_step_1based": "", "max_cube_bottom_clearance_observed_m": "0.0"},
    ) == []
