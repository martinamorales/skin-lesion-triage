"""Tests for confidence intervals by resampling whole lesions (cluster bootstrap)."""

import numpy as np
import pytest

from skin_lesion_triage.bootstrap import lesion_bootstrap_ci
from skin_lesion_triage.selective import wilson_interval


def mean_of(values):
    return float(np.mean(values))


# ---------------------------------------------------------------------------
# How the resampling works
# ---------------------------------------------------------------------------


def test_lesions_are_resampled_whole():
    # Lesion "a" has 1 image, "b" has 2, "c" has 3. Every resample must draw whole
    # lesions: the rows of a lesion appear 0, 1, 2... times its size, never half of it,
    # and the resample is made of exactly 3 lesion draws (as many as the original).
    lesion_ids = np.array(["a", "b", "b", "c", "c", "c"])
    sizes = {"a": 1, "b": 2, "c": 3}
    seen = []

    def record(ids):
        seen.append(ids.copy())
        return 0.0

    lesion_bootstrap_ci(record, lesion_ids, lesion_ids, n_boot=200, seed=0)

    assert len(seen) == 200
    for ids in seen:
        draws = 0
        for lesion, size in sizes.items():
            count = int((ids == lesion).sum())
            assert count % size == 0
            draws += count // size
        assert draws == 3


def test_rows_of_several_arrays_stay_aligned():
    # The i-th row of every array belongs to the same image, also after resampling.
    lesion_ids = np.repeat(np.arange(10), 3)
    x = np.arange(30)
    y = 2 * x

    def check(x_res, y_res):
        assert np.array_equal(y_res, 2 * x_res)
        return 0.0

    lesion_bootstrap_ci(check, lesion_ids, x, y, n_boot=50, seed=0)


def test_same_seed_gives_same_interval_and_other_seed_differs():
    rng = np.random.default_rng(0)
    lesion_ids = np.repeat(np.arange(40), 2)
    values = rng.random(80)

    first = lesion_bootstrap_ci(mean_of, lesion_ids, values, n_boot=300, seed=1)
    again = lesion_bootstrap_ci(mean_of, lesion_ids, values, n_boot=300, seed=1)
    other = lesion_bootstrap_ci(mean_of, lesion_ids, values, n_boot=300, seed=2)

    assert first == again
    assert first != other


# ---------------------------------------------------------------------------
# What the interval says
# ---------------------------------------------------------------------------


def test_no_variation_gives_a_zero_width_interval():
    lesion_ids = np.repeat(np.arange(20), 2)

    low, high = lesion_bootstrap_ci(mean_of, lesion_ids, np.full(40, 0.7), n_boot=200)

    assert low == pytest.approx(0.7)
    assert high == pytest.approx(0.7)


def test_one_image_per_lesion_agrees_with_the_wilson_interval():
    # Without repeated images, resampling lesions = resampling images, so the
    # interval should be close to the usual one for a proportion.
    correct = np.zeros(200, dtype=bool)
    correct[:120] = True  # 60% right
    lesion_ids = np.arange(200)

    low, high = lesion_bootstrap_ci(mean_of, lesion_ids, correct, n_boot=4000, seed=0)
    w_low, w_high = wilson_interval(120, 200)

    assert low == pytest.approx(w_low, abs=0.02)
    assert high == pytest.approx(w_high, abs=0.02)


def test_repeated_images_of_a_lesion_widen_the_interval():
    # 50 lesions photographed 4 times each: 200 images but only 50 independent cases.
    # Counting images as independent (Wilson on 200) is over-confident; the lesion
    # bootstrap must be about as wide as having 50 cases, i.e. roughly twice as wide.
    per_lesion = np.zeros(50, dtype=bool)
    per_lesion[:30] = True  # 60% of lesions right, all 4 images agree
    correct = np.repeat(per_lesion, 4)
    lesion_ids = np.repeat(np.arange(50), 4)

    low, high = lesion_bootstrap_ci(mean_of, lesion_ids, correct, n_boot=4000, seed=0)
    w_low, w_high = wilson_interval(int(correct.sum()), len(correct))

    assert low < 0.6 < high
    assert (high - low) > 1.5 * (w_high - w_low)


def test_a_95_percent_interval_has_the_textbook_width_for_a_mean():
    # For the mean of n independent values, statistics books give a 95% interval
    # of width 2 * 1.96 * std / sqrt(n). The bootstrap should match it (within
    # its random noise, ~3%); a 90% interval would be ~16% narrower.
    values = np.random.default_rng(4).standard_normal(1000)
    textbook_width = 2 * 1.959964 * values.std() / np.sqrt(1000)

    low, high = lesion_bootstrap_ci(mean_of, np.arange(1000), values, seed=0)

    assert (high - low) == pytest.approx(textbook_width, rel=0.07)


def test_higher_confidence_gives_a_wider_interval():
    rng = np.random.default_rng(3)
    lesion_ids = np.repeat(np.arange(60), 2)
    values = rng.random(120)

    ci_90 = lesion_bootstrap_ci(mean_of, lesion_ids, values, confidence=0.90, seed=0)
    ci_99 = lesion_bootstrap_ci(mean_of, lesion_ids, values, confidence=0.99, seed=0)

    assert ci_99[0] < ci_90[0] and ci_90[1] < ci_99[1]


# ---------------------------------------------------------------------------
# Bad inputs
# ---------------------------------------------------------------------------


def test_rejects_arrays_of_a_different_length():
    with pytest.raises(ValueError, match="same length"):
        lesion_bootstrap_ci(mean_of, np.arange(5), np.ones(4))


def test_needs_at_least_one_array():
    with pytest.raises(ValueError, match="array"):
        lesion_bootstrap_ci(lambda: 0.0, np.arange(5))


@pytest.mark.parametrize("confidence", [0.0, 1.0, 1.5])
def test_rejects_impossible_confidence_levels(confidence):
    with pytest.raises(ValueError, match="confidence"):
        lesion_bootstrap_ci(mean_of, np.arange(5), np.ones(5), confidence=confidence)


def test_rejects_a_statistic_that_is_not_a_number():
    # E.g. a sensitivity on a resample that happens to contain no cancers.
    with pytest.raises(ValueError, match="not a number"):
        lesion_bootstrap_ci(lambda v: float("nan"), np.arange(5), np.ones(5), n_boot=10)
