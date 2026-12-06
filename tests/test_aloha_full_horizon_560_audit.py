import pytest

from scripts.analysis.audit_aloha_full_horizon_560 import (
    actions_after_s10,
    classify_loser_contact,
    contact_to_s10_actions,
    exactly_one_s10,
    r4_outcome,
    validate_archived_s10_onset,
    validate_r4_follows_s10,
)


def test_loser_contact_classes_respect_400_cutoff():
    assert classify_loser_contact(None, None) == "No donor contact by 560"
    assert classify_loser_contact(400, None) == "Donor contact by 400; no S10 by 560"
    assert classify_loser_contact(401, None) == "First donor contact after 400; no S10 by 560"


def test_contact_category_rejects_s10_loser_and_out_of_window_contact():
    with pytest.raises(ValueError):
        classify_loser_contact(40, 50)
    with pytest.raises(ValueError):
        classify_loser_contact(561, None)


def test_contact_to_s10_interval_is_inclusive_and_validated():
    assert contact_to_s10_actions(100, 100) == 1
    assert contact_to_s10_actions(100, 109) == 10
    with pytest.raises(ValueError):
        contact_to_s10_actions(110, 109)


def test_actions_remaining_after_s10_uses_confirmation_action():
    assert actions_after_s10(400) == 160
    assert actions_after_s10(560) == 0
    with pytest.raises(ValueError):
        actions_after_s10(0)


def test_archived_s10_onset_is_distinct_from_confirmation():
    validate_archived_s10_onset(214, 223)
    validate_archived_s10_onset(None, None)
    with pytest.raises(ValueError):
        validate_archived_s10_onset(214, 214)
    with pytest.raises(ValueError):
        validate_archived_s10_onset(None, 10)


def test_exactly_one_s10_pair_filter():
    assert exactly_one_s10(10, None)
    assert exactly_one_s10(None, 10)
    assert not exactly_one_s10(10, 20)
    assert not exactly_one_s10(None, None)


def test_every_observed_r4_must_follow_s10_confirmation():
    validate_r4_follows_s10(None, None)
    validate_r4_follows_s10(220, 367)
    with pytest.raises(ValueError):
        validate_r4_follows_s10(None, 367)
    with pytest.raises(ValueError):
        validate_r4_follows_s10(367, 367)


@pytest.mark.parametrize(
    "g,q,expected",
    [
        (1, 1, "both R4"),
        (1, None, "GR00T-only R4"),
        (None, 1, "Qwen-only R4"),
        (None, None, "neither R4"),
    ],
)
def test_r4_outcome_counts_all_four_paired_outcomes(g, q, expected):
    assert r4_outcome(g, q) == expected
