"""Tests for the wording of the demo results.

The text a person reads matters as much as the numbers: a lesion that is not
referred must never be presented as benign.
"""

import re

import pytest

from skin_lesion_triage.demo_text import (
    BAR_MAX,
    DIAGNOSIS_NAMES,
    LIMITS,
    WARNING,
    bar_position,
    decision_card,
    describe,
    example_labels,
    outcome,
    probability_bars,
    result_card,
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
    assert "41.2%" in card
    assert "7.3%" in card


def test_not_referred_card_never_calls_the_lesion_benign():
    card = decision_card(prediction(refer=False, p_cancer=0.021))

    assert "Not referred" in card
    assert "does not mean the lesion is benign" in card
    assert "benign" not in card.lower().replace("does not mean the lesion is benign", "")


def test_the_decision_sets_the_style_of_the_result():
    assert 'class="result refer"' in result_card(prediction(refer=True, p_cancer=0.4), "x.jpg")
    assert 'class="result clear"' in result_card(prediction(refer=False, p_cancer=0.02), "x.jpg")


def test_explanation_of_a_referral_states_the_rule_and_that_most_are_not_cancer():
    text = describe(prediction(refer=True, p_cancer=0.412, top="mel"))

    assert "7.3%" in text
    assert "not to be cancer" in text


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
    card = decision_card(prediction(refer=False, p_cancer=0.0004))
    assert "Probability of cancer: <b>&lt; 0.1%</b>" in card


def test_every_class_has_a_readable_name():
    assert set(DIAGNOSIS_NAMES) == set(CLASSES)


def bar_rows(html):
    return re.findall(r'<div class="row.*?</span></div>', html)


def test_probability_bars_list_every_diagnosis_most_likely_first():
    rows = bar_rows(probability_bars(prediction(refer=True, p_cancer=0.5, top="bkl")))

    assert len(rows) == len(CLASSES)
    assert "Benign keratosis" in rows[0]
    assert "60.0%" in rows[0]


def test_probability_bars_mark_exactly_the_cancer_types_in_words_and_style():
    rows = bar_rows(probability_bars(prediction(refer=True, p_cancer=0.5)))
    in_words = {r for r in rows if "counted as cancer" in r}

    assert in_words == {r for r in rows if 'class="row cancer"' in r}
    assert len(in_words) == 3
    for name in ["Melanoma", "Basal cell carcinoma", "Actinic keratosis"]:
        assert any(name in r for r in in_words)


def test_probability_bars_do_not_present_a_diagnosis():
    # The 7-class diagnosis is unreliable: no headline, and the text says so.
    html = probability_bars(prediction(refer=True, p_cancer=0.5)).lower()
    assert "<h" not in html
    assert "not a diagnosis" in html


@pytest.mark.parametrize(
    ("diagnosis", "refer", "expected"),
    [
        ("mel", True, "Correctly referred"),
        ("mel", False, "missed"),
        ("akiec", False, "missed"),
        ("nv", True, "false alarm"),
        ("nv", False, "Correctly not referred"),
    ],
)
def test_outcome_says_whether_the_decision_was_right(diagnosis, refer, expected):
    assert expected in outcome(diagnosis, refer)


def test_confirmed_diagnosis_is_shown_only_when_known():
    p = prediction(refer=False, p_cancer=0.05)

    assert "Confirmed diagnosis: Melanoma." in result_card(p, "x.jpg", diagnosis="mel")
    assert "Confirmed diagnosis" not in result_card(p, "x.jpg")  # an uploaded image


def test_result_repeats_the_warning_and_starts_with_the_details_closed():
    # MODEL_CARD.md: the warning goes next to the result, not only at the top of the page.
    card = result_card(prediction(refer=True, p_cancer=0.4), "x.jpg")
    visible = card[: card.index('<div class="more">')]

    assert "not a medical device" in visible
    assert "<details open" not in card


def test_example_labels_number_repeated_diagnoses_and_do_not_reveal_the_decision():
    labels = example_labels(["mel", "mel", "bcc", "nv"])

    assert labels == ["Melanoma 1", "Melanoma 2", "Basal cell carcinoma", "Mole"]


def test_warning_and_limits_state_the_main_limits():
    assert "not a medical device" in WARNING.lower()
    assert "not phone photos" in WARNING
    assert "not clinically validated" in LIMITS
    assert "another hospital" in LIMITS
    assert "MODEL_CARD.md" in LIMITS
