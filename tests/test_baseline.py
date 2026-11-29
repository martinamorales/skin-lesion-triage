"""Tests for the baseline classifier on precomputed embeddings.

Like the other tests, these use small synthetic data instead of the real
embeddings, so they run in CI in a fraction of a second and without Google Drive.
"""

import numpy as np
import pandas as pd
import pytest

from skin_lesion_triage.baseline import evaluate, join_embeddings, train_baseline

# ---------------------------------------------------------------------------
# join_embeddings: put the embedding rows in the same order as the metadata
# ---------------------------------------------------------------------------


@pytest.fixture
def metadata() -> pd.DataFrame:
    return pd.DataFrame({"image_id": ["img_a", "img_b", "img_c"], "dx": ["nv", "mel", "nv"]})


def test_join_reorders_embeddings_to_match_the_metadata(metadata):
    # The embeddings come in a different order; each row "remembers" its image
    # (row of img_b is all 2s, etc.) so we can check where it ended up.
    image_ids = ["img_c", "img_a", "img_b"]
    embeddings = np.array([[3.0, 3.0], [1.0, 1.0], [2.0, 2.0]])

    X = join_embeddings(metadata, image_ids, embeddings)

    np.testing.assert_array_equal(X, [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])


def test_join_ignores_embeddings_of_images_not_in_the_metadata(metadata):
    # E.g. the metadata was filtered to one split, but the file has all images.
    image_ids = ["img_a", "img_b", "img_c", "img_extra"]
    embeddings = np.array([[1.0], [2.0], [3.0], [99.0]])

    X = join_embeddings(metadata, image_ids, embeddings)

    np.testing.assert_array_equal(X, [[1.0], [2.0], [3.0]])


def test_join_raises_if_an_image_has_no_embedding(metadata):
    with pytest.raises(ValueError, match="img_c"):
        join_embeddings(metadata, ["img_a", "img_b"], np.zeros((2, 4)))


def test_join_raises_on_duplicate_image_ids(metadata):
    # With duplicates we could not know which row is the right one.
    with pytest.raises(ValueError, match="duplicate"):
        join_embeddings(metadata, ["img_a", "img_a", "img_b", "img_c"], np.zeros((4, 4)))


def test_join_raises_if_ids_and_rows_do_not_match(metadata):
    with pytest.raises(ValueError, match="rows"):
        join_embeddings(metadata, ["img_a", "img_b", "img_c"], np.zeros((2, 4)))


# ---------------------------------------------------------------------------
# train_baseline: standardise + logistic regression
# ---------------------------------------------------------------------------


def make_blobs(n_per_class: dict[str, int], dim: int, separation: float, seed: int):
    """Synthetic "embeddings": one cloud of points per class, each around its own centre."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for k, (label, n) in enumerate(n_per_class.items()):
        centre = np.zeros(dim)
        centre[k] = separation
        X.append(centre + rng.normal(size=(n, dim)))
        y += [label] * n
    return np.vstack(X), np.array(y)


def test_learns_well_separated_classes():
    n = {"bcc": 100, "mel": 100, "nv": 100}
    X_train, y_train = make_blobs(n, dim=16, separation=4.0, seed=0)
    X_test, y_test = make_blobs(n, dim=16, separation=4.0, seed=1)  # new, unseen points

    model = train_baseline(X_train, y_train)

    assert (model.predict(X_test) == y_test).mean() > 0.9


def test_probabilities_are_valid_and_in_sorted_class_order():
    X, y = make_blobs({"nv": 50, "bcc": 50, "mel": 50}, dim=8, separation=3.0, seed=0)

    model = train_baseline(X, y)
    proba = model.predict_proba(X)

    assert list(model.classes_) == ["bcc", "mel", "nv"]
    assert proba.shape == (150, 3)
    assert np.all((proba >= 0) & (proba <= 1))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_scaler_is_fitted_on_the_training_data_only():
    # Anti-leakage: the mean used to centre the data must come from train,
    # because the model must not "see" validation or test data while training.
    X, y = make_blobs({"mel": 30, "nv": 30}, dim=5, separation=3.0, seed=0)

    model = train_baseline(X, y)
    scaler = model[0]  # first step of the pipeline

    np.testing.assert_allclose(scaler.mean_, X.mean(axis=0))


def test_rare_class_is_not_ignored():
    # 95% "nv", 5% "mel", and the two clouds overlap. A model without class
    # weights learns that saying "nv" almost always is a safe bet and misses
    # most melanomas. With balanced weights it must catch more than half.
    X_train, y_train = make_blobs({"mel": 50, "nv": 950}, dim=2, separation=1.5, seed=0)
    X_test, y_test = make_blobs({"mel": 200, "nv": 200}, dim=2, separation=1.5, seed=1)

    model = train_baseline(X_train, y_train)

    is_mel = y_test == "mel"
    mel_recall = (model.predict(X_test[is_mel]) == "mel").mean()
    assert mel_recall > 0.5


# ---------------------------------------------------------------------------
# evaluate: metrics that are honest with imbalanced classes
# ---------------------------------------------------------------------------

LABELS = ["bcc", "mel", "nv"]


def test_perfect_predictions_score_one():
    y = ["nv", "mel", "bcc", "nv"]

    metrics = evaluate(y, y, LABELS)

    assert metrics["balanced_accuracy"] == pytest.approx(1.0)
    assert metrics["macro_f1"] == pytest.approx(1.0)
    assert metrics["recall"] == {"bcc": 1.0, "mel": 1.0, "nv": 1.0}


def test_always_predicting_the_majority_class_is_exposed():
    # 8 of 10 are "nv": plain accuracy would be 80% for a useless model.
    # Balanced accuracy averages the recall of each class: (0 + 0 + 1) / 3.
    y_true = ["nv"] * 8 + ["mel", "bcc"]
    y_pred = ["nv"] * 10

    metrics = evaluate(y_true, y_pred, LABELS)

    assert metrics["balanced_accuracy"] == pytest.approx(1 / 3)
    assert metrics["recall"] == {"bcc": 0.0, "mel": 0.0, "nv": 1.0}


def test_metrics_match_a_hand_computed_example():
    # mel: 4 real, 3 found        -> recall 3/4; predicted "mel" 4 times, 3 right -> precision 3/4
    # nv:  2 real, 1 found        -> recall 1/2; predicted "nv" 2 times, 1 right  -> precision 1/2
    # F1 = 2·P·R / (P + R): mel 0.75, nv 0.5 -> macro-F1 0.625
    y_true = ["mel", "mel", "mel", "mel", "nv", "nv"]
    y_pred = ["mel", "mel", "mel", "nv", "nv", "mel"]

    metrics = evaluate(y_true, y_pred, ["mel", "nv"])

    assert metrics["recall"] == {"mel": 0.75, "nv": 0.5}
    assert metrics["balanced_accuracy"] == pytest.approx(0.625)
    assert metrics["macro_f1"] == pytest.approx(0.625)
