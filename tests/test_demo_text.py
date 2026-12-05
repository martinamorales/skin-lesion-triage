"""Tests for the wording of the demo results.

The text a person reads matters as much as the numbers: a lesion that is not
referred must never be presented as benign.
"""

import pytest

from skin_lesion_triage.demo_text import (
    BAR_MAX,
    DIAGNOSIS_NAMES,
    WARNING,
    bar_position,
    decision_card,
    describe,
    probability_table,
)
from skin_lesion_triage.predict import Prediction

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def prediction(refer, p_cancer, top="nv"):
    rest = (1 - 0.6) / (len(CLASSES) - 1)
    probabilities = {c: (0.6 if c == top else rest) for c in CLASSES}
    return Prediction(refer=refer, p_cancer=p_cancer, threshold=0.073, probabilities=probabilities)


def test_referred_lesion_card_says_refer_and_shows_the_numbers():
    card = decision_card(prediction(refer=True, p_cancer=0.412, top="mel"))

    assert "Refer to a dermatologist" in card
    assert 'class="decision refer"' in card
    assert "41.2%" in card
    assert "7.3%" in card


def test_not_referred_card_has_its_own_style_and_never_says_benign():
    card = decision_card(prediction(refer=False, p_cancer=0.021))

    assert "Not referred" in card
    assert 'class="decision clear"' in card
    assert "benign" not in card.lower()


def test_explanation_of_a_referral_shows_the_numbers():
    text = describe(prediction(refer=True, p_cancer=0.412, top="mel"))

    assert "41.2%" in text
    assert "7.3%" in text


def test_explanation_of_a_non_referral_is_never_called_benign():
    text = describe(prediction(refer=False, p_cancer=0.021))

    assert "does not mean" in text.lower()
    assert "benign" not in text.lower().replace("does not mean the lesion is benign", "")


def test_bar_position_is_linear_up_to_the_axis_end_then_capped():
    assert bar_position(0.0) == 0.0
    assert bar_position(BAR_MAX / 2) == pytest.approx(50.0)
    assert bar_position(BAR_MAX) == pytest.approx(100.0)
    assert bar_position(0.9) == 100.0


def test_bar_shows_the_value_and_the_threshold_where_they_fall():
    card = decision_card(prediction(refer=False, p_cancer=0.05))

    assert f"width: {bar_position(0.05):.1f}%" in card  # the filled part
    assert f"left: {bar_position(0.073):.1f}%" in card  # the threshold line


def test_bar_marks_values_beyond_the_axis_and_only_those():
    # Above the end of the axis the bar is full: an "overflow" mark says the value is larger.
    assert 'class="fill overflow"' in decision_card(prediction(refer=True, p_cancer=0.9))
    assert 'class="fill"' in decision_card(prediction(refer=True, p_cancer=BAR_MAX))
    assert "overflow" not in decision_card(prediction(refer=True, p_cancer=BAR_MAX))


def test_bar_has_a_text_alternative():
    # Screen readers cannot see a bar: the values go in an aria-label too.
    card = decision_card(prediction(refer=True, p_cancer=0.412))
    assert 'role="img"' in card
    assert 'aria-label="Probability of cancer 41.2%, referral threshold 7.3%"' in card


def test_small_probabilities_are_not_rounded_to_zero():
    # "0.0%" would read as "no chance at all".
    assert "0.0%" not in describe(prediction(refer=False, p_cancer=0.0004))
    assert "0.0%" not in decision_card(prediction(refer=False, p_cancer=0.0004)).replace("left: 0.0%", "")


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
