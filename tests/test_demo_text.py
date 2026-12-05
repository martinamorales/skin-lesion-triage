"""Tests for the wording of the demo results.

The text a person reads matters as much as the numbers: a lesion that is not
referred must never be presented as benign.
"""

import pytest

from skin_lesion_triage.demo_text import (
    DIAGNOSIS_NAMES,
    WARNING,
    describe,
    probability_table,
)
from skin_lesion_triage.predict import Prediction

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def prediction(refer, p_cancer, top="nv"):
    rest = (1 - 0.6) / (len(CLASSES) - 1)
    probabilities = {c: (0.6 if c == top else rest) for c in CLASSES}
    return Prediction(refer=refer, p_cancer=p_cancer, threshold=0.073, probabilities=probabilities)


def test_referred_lesion_says_refer_and_shows_the_numbers():
    text = describe(prediction(refer=True, p_cancer=0.412, top="mel"))

    assert "Refer to a dermatologist" in text
    assert "41.2%" in text
    assert "7.3%" in text


def test_not_referred_lesion_is_never_called_benign():
    text = describe(prediction(refer=False, p_cancer=0.021))

    assert "Not referred" in text
    assert "does not mean" in text.lower()
    assert "benign" not in text.lower().replace("does not mean the lesion is benign", "")


def test_small_probabilities_are_not_rounded_to_zero():
    # "0.0%" would read as "no chance at all".
    assert "0.0%" not in describe(prediction(refer=False, p_cancer=0.0004))


def test_every_class_has_a_readable_name():
    assert set(DIAGNOSIS_NAMES) == set(CLASSES)


def test_probability_table_lists_every_diagnosis_most_likely_first():
    table = probability_table(prediction(refer=True, p_cancer=0.5, top="bkl"))
    rows = [line for line in table.splitlines() if line.startswith("| ") and line.rstrip().endswith("% |")]

    assert len(rows) == len(CLASSES)
    assert "Benign keratosis" in rows[0]
    assert "60.0%" in rows[0]


def test_probability_table_marks_the_cancer_types():
    table = probability_table(prediction(refer=True, p_cancer=0.5))
    marked = [line for line in table.splitlines() if "cancer" in line.lower() and "%" in line]

    assert {name for name in ["Melanoma", "Basal cell carcinoma", "Actinic keratosis"]
            if any(name in line for line in marked)} == {"Melanoma", "Basal cell carcinoma", "Actinic keratosis"}
    assert not any("nevus" in line.lower() for line in marked)


def test_probability_table_does_not_present_a_diagnosis():
    # The 7-class diagnosis is unreliable: no headline, and the table says so.
    table = probability_table(prediction(refer=True, p_cancer=0.5)).lower()
    assert not table.lstrip().startswith("#")
    assert "not a diagnosis" in table


def test_warning_states_the_main_limits():
    text = WARNING.lower()
    assert "not a medical device" in text
    assert "dermoscop" in text
