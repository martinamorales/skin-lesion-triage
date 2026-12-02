"""The frozen triage system: every setting from `configs/frozen_config.json` in one object.

Notebooks 06 and 07 evaluate *exactly* the system that was frozen before the test
split was opened. Rebuilding it by hand in each notebook (logits, prior shift,
temperature, threshold) invites small slips, such as forgetting the prior shift.
`build_frozen_triage` builds it once, checks it against the config, and returns
an object that cannot be modified afterwards.

Turning an image embedding into a referral decision takes three steps:

1. the logistic regression gives one logit per class;
2. `shift_class_prior` adds back how common each class is (the model was
   trained with balanced class weights), then the temperature softens the
   probabilities (`apply_temperature`);
3. the lesion is referred if P(cancer) = sum of the cancer-class probabilities
   is at least the frozen threshold.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.pipeline import Pipeline

from skin_lesion_triage.baseline import train_baseline
from skin_lesion_triage.calibration import apply_temperature, shift_class_prior


class ReferralRule:
    """The referral decision, shared by every form of the triage system.

    Subclasses provide `classes`, `cancer_classes` and `threshold`.
    """

    classes: list[str]
    cancer_classes: list[str]
    threshold: float

    def p_cancer(self, proba: np.ndarray) -> np.ndarray:
        """Probability that each image is a cancer: sum of the cancer columns."""
        columns = [self.classes.index(c) for c in self.cancer_classes]
        return np.asarray(proba)[:, columns].sum(axis=1)

    def refer(self, proba: np.ndarray) -> np.ndarray:
        """True for the images the rule sends to a dermatologist."""
        return self.p_cancer(proba) >= self.threshold


@dataclass(frozen=True)
class FrozenTriage(ReferralRule):
    """A trained classifier plus the frozen calibration and referral settings.

    `frozen=True` makes the attributes read-only: assigning to one raises an error.
    """

    model: Pipeline
    classes: list[str]
    prior: np.ndarray  # training class counts, in `classes` order
    temperature: float
    cancer_classes: list[str]
    threshold: float

    def predict_proba(self, X: np.ndarray, prior: Sequence[float] | None = None) -> np.ndarray:
        """Calibrated probabilities, one column per class in `classes` order.

        Args:
            X: Embeddings, one row per image.
            prior: Class prior for the prior shift. Default: the frozen training
                counts (the deployable system). Passing another prior is only
                for sensitivity analyses, e.g. "what if the model knew the true
                prevalence of the new hospital?".
        """
        prior = self.prior if prior is None else prior
        return apply_temperature(shift_class_prior(self.model.decision_function(X), prior), self.temperature)


def build_frozen_triage(config: dict, X_train: np.ndarray, y_train: Sequence[str]) -> FrozenTriage:
    """Train the classifier with the frozen setting and wrap it with the frozen calibration.

    Training is deterministic, so the same training data always gives the same
    model. As a safeguard, the classes and the training class counts must match
    the ones written in the config; otherwise the data is not the one the
    settings were frozen on.

    Raises:
        ValueError: if the training data or the config do not match.
    """
    y_train = np.asarray(y_train)
    classes = list(config["classes"])

    model = train_baseline(X_train, y_train, C=config["classifier"]["C"])
    if list(model.classes_) != classes:
        raise ValueError(f"classes {list(model.classes_)} differ from the frozen classes {classes}")

    frozen_counts = np.array([config["train_class_counts"][c] for c in classes])
    counts = np.array([(y_train == c).sum() for c in classes])
    if not np.array_equal(counts, frozen_counts):
        raise ValueError(f"training class counts {counts.tolist()} differ from the frozen ones {frozen_counts.tolist()}")

    cancer_classes = list(config["referral"]["cancer_classes"])
    unknown = [c for c in cancer_classes if c not in classes]
    if unknown:
        raise ValueError(f"cancer classes {unknown} are not classes of the model")

    return FrozenTriage(
        model=model,
        classes=classes,
        prior=frozen_counts,
        temperature=float(config["temperature"]),
        cancer_classes=cancer_classes,
        threshold=float(config["referral"]["threshold"]),
    )
