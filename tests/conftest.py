"""Fixtures shared by several test files.

pytest loads this file automatically: any test can ask for these fixtures by name.
"""

import numpy as np
import pytest

from skin_lesion_triage.frozen import build_frozen_triage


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
    # A hand-written stand-in for configs/frozen_config.json.
    return {
        "classes": ["bcc", "mel", "nv"],
        "classifier": {"C": 1.0},
        "train_class_counts": {"bcc": 10, "mel": 20, "nv": 70},
        "temperature": 1.5,
        "referral": {"cancer_classes": ["mel", "bcc"], "threshold": 0.3},
    }


@pytest.fixture
def triage(config, training_data):
    return build_frozen_triage(config, *training_data)
