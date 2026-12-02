"""Tests for exporting the frozen triage system to a portable JSON file.

The exported system must behave exactly like the original (same probabilities,
same referral decisions), and a damaged or foreign file must be rejected with a
clear error instead of giving strange probabilities.
"""

import json

import numpy as np
import pytest

from skin_lesion_triage.portable import (
    FORMAT_VERSION,
    export_triage,
    load_triage,
    save_triage,
    triage_from_dict,
)


@pytest.fixture
def new_images():
    # Points the model never saw, spread around and between the three clouds.
    return np.random.default_rng(1).normal(1.5, 2.5, size=(200, 2))


@pytest.fixture
def exported(triage):
    return export_triage(triage, embedding_model="test-encoder")


def through_json(data):
    return json.loads(json.dumps(data))


def test_portable_gives_the_same_probabilities(triage, exported, new_images):
    portable = triage_from_dict(through_json(exported))

    np.testing.assert_allclose(portable.predict_proba(new_images), triage.predict_proba(new_images),
                               rtol=0, atol=1e-12)


def test_portable_makes_the_same_referral_decisions(triage, exported, new_images):
    portable = triage_from_dict(through_json(exported))
    decisions = portable.refer(portable.predict_proba(new_images))

    np.testing.assert_array_equal(decisions, triage.refer(triage.predict_proba(new_images)))
    assert 0 < decisions.sum() < len(decisions)  # both decisions occur, so the check means something


def test_numbers_survive_json_exactly(triage, exported):
    # Python writes the shortest decimal that reads back as the same float: no rounding.
    portable = triage_from_dict(through_json(exported))

    np.testing.assert_array_equal(portable.coef, triage.model[-1].coef_)
    np.testing.assert_array_equal(portable.mean, triage.model[0].mean_)
    assert portable.temperature == triage.temperature
    assert portable.threshold == triage.threshold


def test_export_is_plain_json(exported):
    json.dumps(exported, allow_nan=False)  # raises if a NaN or infinity slipped in
    assert exported["format_version"] == FORMAT_VERSION
    assert exported["embedding_model"] == "test-encoder"


def test_save_and_load_a_file(triage, new_images, tmp_path):
    path = tmp_path / "triage.json"
    save_triage(triage, path, embedding_model="test-encoder")
    portable = load_triage(path)

    assert portable.embedding_model == "test-encoder"
    assert portable.classes == triage.classes
    assert portable.cancer_classes == triage.cancer_classes
    np.testing.assert_allclose(portable.predict_proba(new_images), triage.predict_proba(new_images),
                               rtol=0, atol=1e-12)


def test_another_format_version_is_rejected(exported):
    exported["format_version"] = FORMAT_VERSION + 1
    with pytest.raises(ValueError, match="format version"):
        triage_from_dict(exported)


def test_coefficients_with_the_wrong_shape_are_rejected(exported):
    exported["coef"] = exported["coef"][:-1]  # one class row missing
    with pytest.raises(ValueError, match="coef"):
        triage_from_dict(exported)


def test_scaler_with_the_wrong_length_is_rejected(exported):
    exported["scale"] = exported["scale"] + [1.0]
    with pytest.raises(ValueError, match="scale"):
        triage_from_dict(exported)


def test_nan_in_the_numbers_is_rejected(exported):
    # json.loads accepts the non-standard token NaN, so a damaged file can contain it.
    exported["coef"][0][0] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        triage_from_dict(exported)


def test_zero_scale_is_rejected(exported):
    exported["scale"][0] = 0.0  # would divide by zero
    with pytest.raises(ValueError, match="positive"):
        triage_from_dict(exported)


@pytest.mark.parametrize("threshold", [0.0, 1.0, 1.5])
def test_threshold_outside_zero_one_is_rejected(exported, threshold):
    exported["threshold"] = threshold
    with pytest.raises(ValueError, match="threshold"):
        triage_from_dict(exported)


def test_unknown_cancer_class_is_rejected(exported):
    exported["cancer_classes"] = ["mel", "scc"]
    with pytest.raises(ValueError, match="scc"):
        triage_from_dict(exported)


def test_non_positive_temperature_is_rejected(exported):
    exported["temperature"] = 0.0
    with pytest.raises(ValueError, match="temperature"):
        triage_from_dict(exported)


def test_embeddings_of_the_wrong_size_are_rejected(exported):
    portable = triage_from_dict(exported)
    with pytest.raises(ValueError, match="features"):
        portable.predict_proba(np.zeros((1, 3)))  # the model expects 2 numbers per image


def test_portable_triage_is_immutable(exported):
    portable = triage_from_dict(exported)
    with pytest.raises(AttributeError):
        portable.threshold = 0.5
