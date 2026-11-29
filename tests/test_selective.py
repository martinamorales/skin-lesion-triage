"""Tests for selective prediction and referral (deferring cases to a dermatologist)."""

import numpy as np
import pytest

from skin_lesion_triage.selective import (
    aurc,
    referral_report,
    risk_coverage_curve,
    threshold_for_sensitivity,
    wilson_interval,
)

# ---------------------------------------------------------------------------
# Risk-coverage curve and AURC
# ---------------------------------------------------------------------------

# Hand-made example: 4 cases, from most to least confident, right / wrong / right / wrong.
HAND_CONFIDENCE = np.array([0.9, 0.8, 0.7, 0.6])
HAND_CORRECT = np.array([True, False, True, False])


def test_risk_coverage_matches_a_hand_computed_example():
    # Answer the top 1: 0 wrong of 1 | top 2: 1 of 2 | top 3: 1 of 3 | all 4: 2 of 4.
    curve = risk_coverage_curve(HAND_CONFIDENCE, HAND_CORRECT)

    np.testing.assert_allclose(curve["coverage"], [0.25, 0.5, 0.75, 1.0])
    np.testing.assert_allclose(curve["risk"], [0.0, 1 / 2, 1 / 3, 1 / 2])


def test_aurc_matches_a_hand_computed_example():
    # Average risk over the 4 coverage levels: (0 + 1/2 + 1/3 + 1/2) / 4 = 1/3.
    assert aurc(HAND_CONFIDENCE, HAND_CORRECT) == pytest.approx(1 / 3)


def test_input_order_does_not_matter():
    order = [2, 0, 3, 1]

    shuffled = risk_coverage_curve(HAND_CONFIDENCE[order], HAND_CORRECT[order])

    np.testing.assert_allclose(shuffled["risk"], [0.0, 1 / 2, 1 / 3, 1 / 2])


def test_a_model_that_is_always_right_has_zero_risk_everywhere():
    confidence = np.random.default_rng(0).random(50)

    curve = risk_coverage_curve(confidence, np.ones(50, dtype=bool))

    assert (curve["risk"] == 0).all()
    assert aurc(confidence, np.ones(50, dtype=bool)) == 0


def test_answering_everything_gives_the_plain_error_rate():
    rng = np.random.default_rng(1)
    correct = rng.random(200) < 0.7

    curve = risk_coverage_curve(rng.random(200), correct)

    assert curve["coverage"].iloc[-1] == 1.0
    assert curve["risk"].iloc[-1] == pytest.approx(1 - correct.mean())


def test_the_oracle_is_the_best_possible_ordering():
    # An "oracle" knows in advance which answers are right and puts them first.
    # Using `correct` itself as the confidence gives exactly that ordering:
    # top 1: 0/1, top 2: 0/2, top 3: 1/3, top 4: 2/4 -> (0 + 0 + 1/3 + 1/2) / 4.
    oracle = aurc(HAND_CORRECT.astype(float), HAND_CORRECT)

    assert oracle == pytest.approx((1 / 3 + 1 / 2) / 4)
    assert oracle < aurc(HAND_CONFIDENCE, HAND_CORRECT)


def test_risk_coverage_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        risk_coverage_curve(np.ones(3), np.ones(4, dtype=bool))


# ---------------------------------------------------------------------------
# Choosing a referral threshold for a target sensitivity
# ---------------------------------------------------------------------------


def test_threshold_matches_a_hand_computed_example():
    # Five positives (cancers) and two negatives. To catch 80% of the 5 cancers we must
    # catch 4, so the threshold is the 4th highest cancer score: 0.6.
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.95, 0.1])
    is_positive = np.array([True, True, True, True, True, False, False])

    assert threshold_for_sensitivity(scores, is_positive, target=0.8) == pytest.approx(0.6)


def test_threshold_reaches_the_target_and_is_as_high_as_possible():
    rng = np.random.default_rng(2)
    scores = rng.random(1000)
    is_positive = rng.random(1000) < 0.2

    t = threshold_for_sensitivity(scores, is_positive, target=0.95)

    # Referring everything with score >= t catches at least 95% of the positives...
    assert (scores[is_positive] >= t).mean() >= 0.95
    # ...and any higher threshold would catch fewer than 95% (no needless referrals).
    assert (scores[is_positive] > t).mean() < 0.95


def test_threshold_is_not_fooled_by_floating_point_rounding():
    # In floating point 0.07 * 100 = 7.000000000000001. Rounding that *up* naively
    # would demand 8 positives instead of 7 and pick a lower threshold than needed.
    scores = np.arange(100, 0, -1) / 100  # 1.00, 0.99, ..., 0.01, all positives
    is_positive = np.ones(100, dtype=bool)

    assert threshold_for_sensitivity(scores, is_positive, target=0.07) == pytest.approx(0.94)


@pytest.mark.parametrize("target", [0.0, -0.1, 1.5])
def test_threshold_rejects_impossible_targets(target):
    with pytest.raises(ValueError, match="target"):
        threshold_for_sensitivity(np.array([0.5, 0.6]), np.array([True, False]), target)


def test_threshold_needs_at_least_one_positive():
    with pytest.raises(ValueError, match="positive"):
        threshold_for_sensitivity(np.array([0.5, 0.6]), np.array([False, False]), 0.9)


# ---------------------------------------------------------------------------
# Referral report and confidence interval
# ---------------------------------------------------------------------------


def test_referral_report_matches_a_hand_computed_example():
    # Refer every case with score >= 0.5: the cases scored 0.9, 0.6 and 0.7.
    # Two of them are cancers; 0.6 is a healthy lesion referred unnecessarily.
    # The third cancer (score 0.1) is missed. Sensitivity counts only the cancers
    # caught (2 of 3), not every referral.
    scores = np.array([0.9, 0.6, 0.7, 0.1, 0.4])
    is_positive = np.array([True, False, True, True, False])

    report = referral_report(scores, is_positive, threshold=0.5)

    assert report["referral_rate"] == pytest.approx(3 / 5)
    assert report["sensitivity"] == pytest.approx(2 / 3)
    assert report["n_referred"] == 3
    assert report["n_positive"] == 3
    assert report["n_missed"] == 1
    low, high = report["sensitivity_ci"]
    assert low < 2 / 3 < high


def test_wilson_interval_matches_reference_values():
    # 8 successes out of 10: the classic textbook example.
    low, high = wilson_interval(8, 10)

    assert low == pytest.approx(0.4902, abs=1e-4)
    assert high == pytest.approx(0.9433, abs=1e-4)


def test_wilson_interval_stays_inside_zero_and_one():
    # 10 out of 10 does not mean "certainly 100%": with only 10 cases the true
    # rate could plausibly be as low as ~72%.
    low, high = wilson_interval(10, 10)

    assert low == pytest.approx(0.7225, abs=1e-4)
    assert high == pytest.approx(1.0)


def test_wilson_interval_narrows_with_more_cases():
    small = wilson_interval(8, 10)
    large = wilson_interval(800, 1000)

    assert large[1] - large[0] < small[1] - small[0]
