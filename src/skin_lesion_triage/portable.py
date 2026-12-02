"""The frozen triage system as a small, portable JSON file.

`FrozenTriage` holds a scikit-learn pipeline, which is rebuilt by training on the
HAM10000 embeddings. A demo should not need the training data, and saving the
pipeline with `pickle` is a bad idea: loading a pickle can run arbitrary code, and
it breaks when the scikit-learn version changes.

The pipeline is only arithmetic, so a few arrays describe it completely:

    logits = ((x - mean) / scale) @ coef.T + intercept     (StandardScaler + LogisticRegression)

followed by the frozen prior shift, temperature and referral threshold. This
module writes those numbers to JSON and reads them back with numpy only.
JSON keeps every float exactly: Python writes the shortest decimal that reads
back as the same number.

Precision: the portable system always computes in float64. On float64 input it
gives exactly the scikit-learn probabilities. On float32 embeddings (as stored
by notebook 02) scikit-learn does part of the arithmetic in float32, so the two
differ by up to ~1e-6; on HAM10000 the closest image is ~1e-5 from the referral
threshold, and every decision is the same.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from skin_lesion_triage.calibration import apply_temperature, shift_class_prior
from skin_lesion_triage.frozen import FrozenTriage, ReferralRule

FORMAT_VERSION = 1


@dataclass(frozen=True)
class PortableTriage(ReferralRule):
    """The frozen triage system rebuilt from plain numbers (no scikit-learn needed)."""

    embedding_model: str
    classes: list[str]
    mean: np.ndarray  # (n_features,)
    scale: np.ndarray  # (n_features,)
    coef: np.ndarray  # (n_classes, n_features)
    intercept: np.ndarray  # (n_classes,)
    prior: np.ndarray  # training class counts, in `classes` order
    temperature: float
    cancer_classes: list[str]
    threshold: float

    @property
    def n_features(self) -> int:
        return len(self.mean)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Calibrated probabilities, one column per class in `classes` order."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if X.shape[1] != self.n_features:
            raise ValueError(f"expected {self.n_features} features per image, got {X.shape[1]}")
        logits = ((X - self.mean) / self.scale) @ self.coef.T + self.intercept
        return apply_temperature(shift_class_prior(logits, self.prior), self.temperature)


def export_triage(triage: FrozenTriage, embedding_model: str) -> dict:
    """Every number the frozen system needs, as a JSON-ready dictionary.

    Args:
        triage: The frozen system, built with `build_frozen_triage`.
        embedding_model: Name of the image encoder whose embeddings the system
            expects (e.g. "dinov2"); a demo must use the same one.
    """
    scaler, classifier = triage.model[0], triage.model[-1]
    if list(classifier.classes_) != list(triage.classes):
        raise ValueError("the classifier's classes differ from the triage classes")
    return {
        "format_version": FORMAT_VERSION,
        "embedding_model": embedding_model,
        "classes": list(triage.classes),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": classifier.coef_.tolist(),
        "intercept": classifier.intercept_.tolist(),
        "prior": np.asarray(triage.prior).tolist(),
        "temperature": float(triage.temperature),
        "cancer_classes": list(triage.cancer_classes),
        "threshold": float(triage.threshold),
    }


def triage_from_dict(data: dict) -> PortableTriage:
    """Rebuild the system from `export_triage` output, checking that it is consistent.

    Raises:
        ValueError: if the format version is unknown or the numbers do not fit together.
    """
    if data.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"unknown format version {data.get('format_version')!r}; expected {FORMAT_VERSION}")

    classes = list(data["classes"])
    mean = np.asarray(data["mean"], dtype=float)
    n_classes, n_features = len(classes), len(mean)
    arrays = {
        "mean": (mean, (n_features,)),
        "scale": (np.asarray(data["scale"], dtype=float), (n_features,)),
        "coef": (np.asarray(data["coef"], dtype=float), (n_classes, n_features)),
        "intercept": (np.asarray(data["intercept"], dtype=float), (n_classes,)),
        "prior": (np.asarray(data["prior"], dtype=float), (n_classes,)),
    }
    for name, (array, shape) in arrays.items():
        if array.shape != shape:
            raise ValueError(f"{name} has shape {array.shape}, expected {shape}")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} contains NaN or infinite values")
    if np.any(arrays["scale"][0] <= 0) or np.any(arrays["prior"][0] <= 0):
        raise ValueError("scale and prior must be positive")

    cancer_classes = list(data["cancer_classes"])
    unknown = [c for c in cancer_classes if c not in classes]
    if unknown:
        raise ValueError(f"cancer classes {unknown} are not classes of the model")
    temperature = float(data["temperature"])
    if not temperature > 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    threshold = float(data["threshold"])
    if not 0 < threshold < 1:
        raise ValueError(f"threshold must be between 0 and 1, got {threshold}")

    return PortableTriage(
        embedding_model=str(data["embedding_model"]),
        classes=classes,
        **{name: array for name, (array, _) in arrays.items()},
        temperature=temperature,
        cancer_classes=cancer_classes,
        threshold=threshold,
    )


def save_triage(triage: FrozenTriage, path: str | Path, embedding_model: str) -> None:
    """Write the frozen system to a JSON file."""
    data = export_triage(triage, embedding_model)
    Path(path).write_text(json.dumps(data, allow_nan=False) + "\n", encoding="utf-8")


def load_triage(path: str | Path) -> PortableTriage:
    """Read a system written by `save_triage`."""
    return triage_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
