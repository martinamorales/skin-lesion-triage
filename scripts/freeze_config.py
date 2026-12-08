"""Freeze every decision of the triage model before the final evaluation on test.

Run once, before anyone looks at the test split:

    uv run python scripts/freeze_config.py

It refits the chosen pipeline on the **training split only** (no validation or
test images are used) and writes `configs/frozen_config.json`: the classifier
setting, the class prior, the temperature and the referral threshold, at full
precision, plus SHA-256 fingerprints of the input files. Committing that file
before the evaluation notebook exists records that nothing was tuned on test (a
"pre-registration"). The original commit is 974926b, in pull request #9.

Decisions that come from earlier notebooks (with the validation split):
    * DINOv2 embeddings, logistic regression with C = 0.01   (notebook 03)
    * prior shift with the training class counts + temperature (notebook 04)
    * refer if P(mel) + P(bcc) + P(akiec) >= threshold, the threshold chosen
      on out-of-fold training predictions to catch 95% of cancers (notebook 05)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from skin_lesion_triage.baseline import join_embeddings
from skin_lesion_triage.calibration import (
    apply_temperature,
    fit_temperature,
    out_of_fold_logits,
    shift_class_prior,
)
from skin_lesion_triage.download import DEFAULT_DATA_DIR, HAM10000_FILES, download_file
from skin_lesion_triage.embeddings import load_embeddings
from skin_lesion_triage.selective import threshold_for_sensitivity
from skin_lesion_triage.splits import make_splits

MODEL_NAME = "dinov2"
C = 0.01
CANCERS = ["mel", "bcc", "akiec"]
TARGET_SENSITIVITY = 0.95

EMBEDDINGS_FILE = Path("data/embeddings") / f"{MODEL_NAME}.npz"
OUTPUT_FILE = Path("configs/frozen_config.json")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    metadata_entry = next(f for f in HAM10000_FILES if f.filename.endswith(".csv"))
    metadata_file = download_file(metadata_entry, DEFAULT_DATA_DIR)
    meta = make_splits(pd.read_csv(metadata_file))

    # From here on only training rows exist: validation and test are dropped.
    train_meta = meta[meta["split"] == "train"].reset_index(drop=True)
    image_ids, embeddings = load_embeddings(EMBEDDINGS_FILE)
    X = join_embeddings(train_meta, image_ids, embeddings)
    y = train_meta["dx"].to_numpy()

    classes = sorted(np.unique(y).tolist())  # same order as model.classes_
    train_counts = pd.Series(y).value_counts().reindex(classes).to_numpy()

    oof_logits, oof_classes = out_of_fold_logits(X, y, train_meta["lesion_id"].to_numpy(), C=C)
    assert list(oof_classes) == classes
    oof_shifted = shift_class_prior(oof_logits, train_counts)
    temperature = fit_temperature(oof_shifted, np.searchsorted(classes, y))

    proba = apply_temperature(oof_shifted, temperature)
    p_cancer = proba[:, [classes.index(c) for c in CANCERS]].sum(axis=1)
    threshold = threshold_for_sensitivity(p_cancer, np.isin(y, CANCERS), TARGET_SENSITIVITY)

    config = {
        "embedding_model": MODEL_NAME,
        "classifier": {"type": "StandardScaler + LogisticRegression(class_weight='balanced')",
                       "C": C},
        "trained_on": "train split only",
        "n_train_images": int(len(y)),
        "classes": classes,
        "train_class_counts": {c: int(n) for c, n in zip(classes, train_counts)},
        "temperature": temperature,
        "referral": {
            "rule": "refer if sum of probabilities of cancer_classes >= threshold",
            "cancer_classes": CANCERS,
            "target_sensitivity": TARGET_SENSITIVITY,
            "threshold": threshold,
        },
        "input_sha256": {
            "metadata": sha256(metadata_file),
            "embeddings": sha256(EMBEDDINGS_FILE),
        },
    }
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT_FILE}: T = {temperature:.4f}, threshold = {threshold:.4f}")


if __name__ == "__main__":
    main()
