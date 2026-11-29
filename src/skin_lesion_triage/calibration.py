"""Probability calibration: measuring it and fixing it with temperature scaling.

A model is *calibrated* when its confidence matches its accuracy: of all the
cases where it says "80% sure", about 80% should be right. Before letting the
model decide when to defer a case to a dermatologist, its probabilities have
to be trustworthy in this sense.

* `reliability_curve` and `expected_calibration_error` measure calibration.
* `fit_temperature` / `apply_temperature` fix it with *temperature scaling*:
  all logits are divided by one number T. T > 1 softens over-confident
  probabilities, T < 1 sharpens under-confident ones. The ranking of the
  classes never changes, so neither do the predictions.
* `out_of_fold_logits` produces honest predictions for the training images, so
  T can be fitted without touching the validation or test splits.

Convention: labels are integer indices into the columns of `proba` / `logits`
(column k = class k, in the model's `classes_` order).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from skin_lesion_triage.baseline import make_baseline


def _check_labels(labels: np.ndarray, n_classes: int, n_rows: int) -> np.ndarray:
    labels = np.asarray(labels)
    if len(labels) != n_rows:
        raise ValueError(f"got {len(labels)} labels for {n_rows} rows")
    if not np.issubdtype(labels.dtype, np.integer) or labels.min() < 0 or labels.max() >= n_classes:
        raise ValueError(
            f"each label must be a column index between 0 and {n_classes - 1}; "
            "convert class names with np.searchsorted(model.classes_, y)"
        )
    return labels


def apply_temperature(logits: np.ndarray, T: float) -> np.ndarray:
    """Turn logits into probabilities after dividing them by the temperature T.

    `scipy.special.softmax` subtracts the largest logit of each row before
    exponentiating. That does not change the result (it cancels out in the
    division) but keeps exp() from overflowing to infinity with large logits.
    """
    if not T > 0:
        raise ValueError(f"temperature must be positive, got {T}")
    return softmax(np.asarray(logits, dtype=float) / T, axis=1)


def shift_class_prior(logits: np.ndarray, prior: Sequence[float]) -> np.ndarray:
    """Undo the effect of balanced class weights on the probabilities.

    A model trained with `class_weight="balanced"` learns as if every class
    were equally common. Bayes' rule says the probability of a class is
    proportional to how well the image fits that class *times how common the
    class is* (its prior). Adding log(prior) to the logits puts that second
    factor back. Unlike temperature scaling, this **can change predictions**:
    rare classes need more evidence to win.

    Args:
        logits: One row per image, one column per class.
        prior: How common each class is, in the same column order. Counts or
            proportions both work (only the ratios matter). Use the training
            class counts to get probabilities for a population like the
            training data.
    """
    logits = np.asarray(logits, dtype=float)
    prior = np.asarray(prior, dtype=float)
    if prior.shape != (logits.shape[1],):
        raise ValueError(f"prior must have one value per class ({logits.shape[1]}), got {prior.shape}")
    if not np.all(prior > 0):
        raise ValueError(f"every class prior must be positive, got {prior}")
    return logits + np.log(prior / prior.sum())


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Find the temperature that makes the probabilities most honest.

    "Most honest" = lowest negative log-likelihood: the average of -log(probability
    given to the true class). It punishes confident mistakes heavily, and also
    needless hesitation, so its minimum is reached by calibrated probabilities.
    """
    logits = np.asarray(logits, dtype=float)
    labels = _check_labels(labels, logits.shape[1], len(logits))
    rows = np.arange(len(labels))

    def nll(log_T: float) -> float:
        return -log_softmax(logits / np.exp(log_T), axis=1)[rows, labels].mean()

    # Search over log(T), so 0.05 < T < 20, with T = 1 ("change nothing") in the middle.
    result = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(result.x))


def reliability_curve(proba: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> pd.DataFrame:
    """Group predictions by confidence and compare confidence with accuracy.

    Confidence is the probability of the predicted class. The range 0-1 is cut
    into `n_bins` equal bins (each including its upper edge). Returns one row
    per non-empty bin with the mean `confidence`, the `accuracy` (share of
    right predictions) and the `count` of images. A calibrated model has
    confidence ≈ accuracy in every bin.
    """
    proba = np.asarray(proba, dtype=float)
    labels = _check_labels(labels, proba.shape[1], len(proba))

    confidence = proba.max(axis=1)
    correct = proba.argmax(axis=1) == labels
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_index = np.digitize(confidence, edges[1:-1], right=True)

    curve = (
        pd.DataFrame({"bin": bin_index, "confidence": confidence, "accuracy": correct})
        .groupby("bin")
        .agg(confidence=("confidence", "mean"), accuracy=("accuracy", "mean"),
             count=("accuracy", "size"))
    )
    return curve.reset_index(drop=True)


def expected_calibration_error(proba: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Average gap between confidence and accuracy, weighted by the images in each bin.

    0 means perfectly calibrated; 0.1 means the model's confidence is off by
    10 percentage points on average.
    """
    curve = reliability_curve(proba, labels, n_bins)
    weights = curve["count"] / curve["count"].sum()
    return float((weights * (curve["confidence"] - curve["accuracy"]).abs()).sum())


def out_of_fold_logits(
    X: np.ndarray,
    y: Sequence[str],
    groups: Sequence,
    C: float,
    n_splits: int = 5,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Logits for every training image from a baseline model that never saw its lesion.

    The images are split into `n_splits` folds, keeping all images of a group
    (lesion) in the same fold and the class proportions similar in each fold.
    Each fold is predicted by a fresh baseline trained on the other folds.

    Returns `(logits, classes)`: one row per image, columns in `classes` order.
    """
    y = np.asarray(y)
    classes = np.unique(y)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    logits = cross_val_predict(
        make_baseline(C), X, y, groups=groups, cv=cv, method="decision_function"
    )
    if logits.ndim == 1:
        # With two classes sklearn returns a single score (the logit of class 1
        # relative to class 0); as two columns [0, score], softmax gives the same
        # probabilities as the model.
        logits = np.column_stack([np.zeros_like(logits), logits])
    return logits, classes
