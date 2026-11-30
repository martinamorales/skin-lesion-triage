"""Tests for the frozen triage system built from `configs/frozen_config.json`.

Small synthetic data and a hand-written config, so they run in CI in well under
a second. The real config is only checked for its shape.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from skin_lesion_triage.calibration import apply_temperature, shift_class_prior
from skin_lesion_triage.frozen import build_frozen_triage

CLASSES = ["bcc", "mel", "nv"]


@pytest.fixture
def training_data():
    # Three well-separated clouds, one per class, with unequal class sizes.
    rng = np.random.default_rng(0)
    counts = {"bcc": 10, "mel": 20, "nv": 70}
    centers = {"bcc": [4.0, 0.0], "mel": [0.0, 4.0], "nv": [0.0, 0.0]}
    X = np.vstack([rng.normal(centers[c], 0.5, size=(n, 2)) for c, n in counts.items()])
    y = np.concatenate([[c] * n for c, n in counts.items()])
    return X, y


@pytest.fixture
def config():
    return {
        "classes": CLASSES,
        "classifier": {"C": 1.0},
        "train_class_counts": {"bcc": 10, "mel": 20, "nv": 70},
        "temperature": 1.5,
        "referral": {"cancer_classes": ["mel", "bcc"], "threshold": 0.3},
    }


@pytest.fixture
def triage(config, training_data):
    return build_frozen_triage(config, *training_data)


def test_build_uses_the_frozen_settings(triage):
    assert triage.classes == CLASSES
    assert triage.temperature == 1.5
    assert triage.threshold == 0.3
    np.testing.assert_array_equal(triage.prior, [10, 20, 70])
    assert triage.model[-1].C == 1.0


def test_proba_is_logits_then_prior_shift_then_temperature(triage, training_data):
    # The same chain notebooks 04-06 applied by hand.
    X, _ = training_data
    expected = apply_temperature(shift_class_prior(triage.model.decision_function(X), [10, 20, 70]), 1.5)

    np.testing.assert_allclose(triage.predict_proba(X), expected)


def test_proba_rows_sum_to_one(triage, training_data):
    np.testing.assert_allclose(triage.predict_proba(training_data[0]).sum(axis=1), 1.0)


def test_another_prior_can_be_given(triage, training_data):
    # The pre-registered prevalence analysis: same model and temperature, other prior.
    X, _ = training_data
    expected = apply_temperature(shift_class_prior(triage.model.decision_function(X), [1, 1, 1]), 1.5)

    np.testing.assert_allclose(triage.predict_proba(X, prior=[1, 1, 1]), expected)


def test_more_cancer_in_the_prior_raises_the_cancer_probability(triage, training_data):
    X, _ = training_data
    p_default = triage.p_cancer(triage.predict_proba(X))
    p_more_cancer = triage.p_cancer(triage.predict_proba(X, prior=[30, 40, 30]))

    assert np.all(p_more_cancer > p_default)


def test_p_cancer_adds_the_cancer_columns(triage):
    proba = np.array([[0.1, 0.2, 0.7], [0.5, 0.4, 0.1]])  # columns: bcc, mel, nv

    np.testing.assert_allclose(triage.p_cancer(proba), [0.3, 0.9])


def test_refer_compares_p_cancer_with_the_threshold(triage):
    # Threshold 0.3: equal counts as referred (the rule is ">=").
    proba = np.array([[0.1, 0.1, 0.8], [0.1, 0.2, 0.7], [0.2, 0.3, 0.5]])

    np.testing.assert_array_equal(triage.refer(proba), [False, True, True])


def test_build_rejects_training_counts_that_differ_from_the_config(config, training_data):
    X, y = training_data
    with pytest.raises(ValueError, match="training class counts"):
        build_frozen_triage(config, X[1:], y[1:])  # one bcc image fewer


def test_build_rejects_classes_that_differ_from_the_config(config, training_data):
    config["classes"] = ["bcc", "mel", "vasc"]
    config["train_class_counts"] = {"bcc": 10, "mel": 20, "vasc": 70}
    with pytest.raises(ValueError, match="classes"):
        build_frozen_triage(config, *training_data)


def test_unknown_cancer_class_is_rejected(config, training_data):
    config["referral"]["cancer_classes"] = ["mel", "scc"]
    with pytest.raises(ValueError, match="scc"):
        build_frozen_triage(config, *training_data)


def test_triage_is_immutable(triage):
    # Frozen means frozen: the settings cannot be changed after building.
    with pytest.raises(AttributeError):
        triage.threshold = 0.5


def test_real_frozen_config_has_every_field_the_builder_reads():
    path = Path(__file__).parents[1] / "configs" / "frozen_config.json"
    config = json.loads(path.read_text(encoding="utf-8"))

    assert set(config["train_class_counts"]) == set(config["classes"])
    assert {"C"} <= set(config["classifier"])
    assert {"cancer_classes", "threshold"} <= set(config["referral"])
    assert config["temperature"] > 0
