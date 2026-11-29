"""Tests for probability calibration (reliability, ECE, temperature scaling).

Labels are passed as integer indices into the columns of `proba` / `logits`
(column k = class k), the usual convention for these metrics.
"""

import numpy as np
import pytest

from skin_lesion_triage.calibration import (
    apply_temperature,
    expected_calibration_error,
    fit_temperature,
    out_of_fold_logits,
    reliability_curve,
)


def sample_labels(logits: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw one label per row from softmax(logits): the logits are then *perfectly* calibrated."""
    proba = np.exp(logits - logits.max(axis=1, keepdims=True))
    proba /= proba.sum(axis=1, keepdims=True)
    cumulative = proba.cumsum(axis=1)
    return (rng.random((len(proba), 1)) > cumulative).sum(axis=1)


# ---------------------------------------------------------------------------
# Expected calibration error and reliability curve
# ---------------------------------------------------------------------------

# Hand-made example with 4 images and 2 classes:
#   two images with confidence 0.9 -> 1 right, 1 wrong -> accuracy 0.5 (overconfident)
#   two images with confidence 0.6 -> both right       -> accuracy 1.0 (underconfident)
HAND_PROBA = np.array([[0.9, 0.1], [0.9, 0.1], [0.4, 0.6], [0.4, 0.6]])
HAND_LABELS = np.array([0, 1, 1, 1])


def test_ece_matches_a_hand_computed_example():
    # ECE = sum over bins of (share of images) x |confidence - accuracy|
    #     = 2/4 x |0.9 - 0.5| + 2/4 x |0.6 - 1.0| = 0.2 + 0.2 = 0.4
    assert expected_calibration_error(HAND_PROBA, HAND_LABELS, n_bins=10) == pytest.approx(0.4)


def test_reliability_curve_lists_only_non_empty_bins():
    curve = reliability_curve(HAND_PROBA, HAND_LABELS, n_bins=10)

    assert list(curve["count"]) == [2, 2]
    np.testing.assert_allclose(curve["confidence"], [0.6, 0.9])
    np.testing.assert_allclose(curve["accuracy"], [1.0, 0.5])


def test_ece_is_zero_when_always_right_with_full_confidence():
    proba = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

    assert expected_calibration_error(proba, np.array([0, 1, 2])) == pytest.approx(0.0)


def test_ece_is_close_to_zero_for_a_perfectly_calibrated_model():
    rng = np.random.default_rng(0)
    logits = rng.normal(scale=2.0, size=(100_000, 3))
    labels = sample_labels(logits, rng)

    proba = apply_temperature(logits, 1.0)

    assert expected_calibration_error(proba, labels) < 0.01


def test_ece_rejects_labels_that_are_not_column_indices():
    with pytest.raises(ValueError, match="label"):
        expected_calibration_error(HAND_PROBA, np.array([0, 1, 2, 1]))


# ---------------------------------------------------------------------------
# Temperature scaling
# ---------------------------------------------------------------------------


def test_temperature_does_not_change_any_prediction():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(500, 7))

    for T in (0.5, 1.0, 3.0):
        proba = apply_temperature(logits, T)
        np.testing.assert_array_equal(proba.argmax(axis=1), logits.argmax(axis=1))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_higher_temperature_means_lower_confidence():
    logits = np.array([[2.0, 0.0, -1.0]])

    confidence = [apply_temperature(logits, T).max() for T in (0.5, 1.0, 2.0, 5.0)]

    assert confidence == sorted(confidence, reverse=True)


def test_temperature_is_numerically_stable_with_huge_logits():
    # A naive exp(1000) overflows to infinity and gives NaN probabilities.
    proba = apply_temperature(np.array([[1000.0, 0.0], [-1000.0, 1000.0]]), 1.0)

    assert np.all(np.isfinite(proba))
    np.testing.assert_allclose(proba, [[1.0, 0.0], [0.0, 1.0]])


@pytest.mark.parametrize("T", [0.0, -1.0])
def test_temperature_must_be_positive(T):
    with pytest.raises(ValueError, match="positive"):
        apply_temperature(np.zeros((2, 3)), T)


def test_fit_temperature_finds_one_for_an_already_calibrated_model():
    rng = np.random.default_rng(1)
    logits = rng.normal(scale=2.0, size=(20_000, 3))
    labels = sample_labels(logits, rng)

    assert fit_temperature(logits, labels) == pytest.approx(1.0, rel=0.05)


def test_fit_temperature_undoes_overconfidence():
    # The model's logits are 3x too large: it is far more confident than it should be.
    # The fitted temperature must divide them back by ~3.
    rng = np.random.default_rng(2)
    logits = rng.normal(scale=2.0, size=(20_000, 3))
    labels = sample_labels(logits, rng)

    T = fit_temperature(3 * logits, labels)

    assert T == pytest.approx(3.0, rel=0.05)
    calibrated = apply_temperature(3 * logits, T)
    raw = apply_temperature(3 * logits, 1.0)
    assert expected_calibration_error(calibrated, labels) < expected_calibration_error(raw, labels)


# ---------------------------------------------------------------------------
# Out-of-fold logits: honest predictions for the training images
# ---------------------------------------------------------------------------


def test_out_of_fold_logits_have_one_row_per_image_and_sorted_classes():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 5))
    y = np.array(["nv", "mel", "bcc"] * 40)
    groups = np.repeat(np.arange(60), 2)

    logits, classes = out_of_fold_logits(X, y, groups, C=1.0, n_splits=3)

    assert logits.shape == (120, 3)
    assert list(classes) == ["bcc", "mel", "nv"]


def test_out_of_fold_logits_never_predict_a_lesion_seen_in_training():
    # 200 "lesions", each photographed 3 times (nearly identical vectors), with RANDOM
    # labels: there is nothing real to learn. A flexible model memorises every lesion,
    # so if any photo of a lesion were in the training fold, its other photos would be
    # "predicted" almost perfectly. Split by lesion, the accuracy must stay near chance.
    rng = np.random.default_rng(0)
    n_lesions, photos, dim = 200, 3, 300
    lesion_vectors = rng.normal(size=(n_lesions, dim))
    X = np.repeat(lesion_vectors, photos, axis=0) + 0.01 * rng.normal(size=(n_lesions * photos, dim))
    y = np.repeat(rng.choice(["mel", "nv"], size=n_lesions), photos)
    groups = np.repeat(np.arange(n_lesions), photos)

    logits, classes = out_of_fold_logits(X, y, groups, C=100.0, n_splits=5)

    # Measured while writing this test: ~0.58 when split by lesion, ~0.99 when the
    # photos of a lesion are spread across folds (leakage). 0.70 is far from both.
    accuracy = (classes[logits.argmax(axis=1)] == y).mean()
    assert accuracy < 0.70
