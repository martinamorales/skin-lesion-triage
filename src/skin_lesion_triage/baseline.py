"""Baseline classifier: logistic regression on frozen foundation-model embeddings.

The foundation model (DINOv2 or BiomedCLIP) already turned every image into a
vector of numbers. Here we train the simplest reasonable classifier on top of
those vectors. It gives us:

* a reference score that any fancier model has to beat, and
* a fair comparison of the two foundation models: same classifier, same data,
  only the embeddings change.

Logistic regression also outputs probabilities, which later phases need for
calibration and for deciding when to defer a case to a dermatologist.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


def join_embeddings(
    metadata: pd.DataFrame, image_ids: Sequence[str], embeddings: np.ndarray
) -> np.ndarray:
    """Return the embedding rows in the same order as the rows of `metadata`.

    Rows are matched by `image_id`, never by position, so the result is right
    even if the embeddings file is in a different order or contains extra images
    (e.g. `metadata` was filtered to a single split).

    Raises:
        ValueError: if ids and rows don't match, an id is repeated, or an image
            in `metadata` has no embedding.
    """
    image_ids = list(image_ids)
    embeddings = np.asarray(embeddings)
    if embeddings.ndim != 2 or len(image_ids) != len(embeddings):
        raise ValueError(
            f"got {len(image_ids)} image ids but embeddings of shape {embeddings.shape}; "
            "expected one 2-D row per id (same number of ids and rows)"
        )

    index = pd.Index(image_ids)
    if index.has_duplicates:
        duplicates = index[index.duplicated()].unique().tolist()
        raise ValueError(f"duplicate image ids in the embeddings: {duplicates[:5]}")

    # Position of each metadata image inside `image_ids` (-1 if it is not there).
    positions = index.get_indexer(metadata["image_id"])
    missing = metadata["image_id"][positions == -1].tolist()
    if missing:
        raise ValueError(f"{len(missing)} images have no embedding, e.g. {missing[:5]}")

    return embeddings[positions]


def make_baseline(C: float = 1.0) -> Pipeline:
    """The baseline model, not yet trained: standardisation + logistic regression.

    See `train_baseline` for why each piece is there. Having the untrained model
    separately lets cross-validation train fresh copies of exactly the same model.
    """
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C, class_weight="balanced", max_iter=2000),
    )


def train_baseline(X_train: np.ndarray, y_train: Sequence[str], C: float = 1.0) -> Pipeline:
    """Fit standardisation + logistic regression on the training data.

    * `StandardScaler` puts every embedding dimension on the same scale (mean 0,
      std 1). Being inside the pipeline, it learns that mean and std from the
      training data only, and reuses them for validation/test: no leakage.
    * `class_weight="balanced"` makes mistakes on rare classes (e.g. melanoma)
      cost more, in inverse proportion to how frequent each class is. Without
      it the model would learn to favour "nv", which is 67% of HAM10000.
    * `C` is the inverse of the regularisation strength: smaller C means a
      simpler model that is less likely to memorise the training set. It is
      chosen by comparing scores on the validation split.
    """
    return make_baseline(C).fit(X_train, y_train)


def evaluate(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]
) -> dict[str, object]:
    """Metrics that stay honest when classes are imbalanced.

    Returns a dict with:
        balanced_accuracy: mean of the per-class recalls. Always predicting the
            majority class scores 1 / n_classes, not its (high) plain accuracy.
        macro_f1: F1 of each class, averaged with equal weight per class.
        recall: per-class recall ("sensitivity"), e.g. the share of real
            melanomas the model catches.
    """
    labels = list(labels)
    recalls = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "recall": {label: float(r) for label, r in zip(labels, recalls)},
    }
