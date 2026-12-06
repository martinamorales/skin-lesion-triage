"""The words the demo shows next to each result.

Kept apart from the Gradio interface so they can be tested without it. The
rules follow MODEL_CARD.md: the limits are stated next to the result, and a
lesion that is not referred is never presented as benign.
"""

from __future__ import annotations

from skin_lesion_triage.predict import Prediction

DIAGNOSIS_NAMES = {
    "mel": "Melanoma",
    "bcc": "Basal cell carcinoma",
    "akiec": "Actinic keratosis / Bowen's disease",
    "nv": "Melanocytic nevus (mole)",
    "bkl": "Benign keratosis",
    "df": "Dermatofibroma",
    "vasc": "Vascular lesion",
}

CANCER_CLASSES = {"mel", "bcc", "akiec"}

MODEL_CARD_URL = "https://github.com/martinamorales/skin-lesion-triage/blob/main/MODEL_CARD.md"

WARNING = (
    "<b>Research demo, not a medical device.</b> Do not use it for health decisions. "
    "Dermoscopic images only, not phone photos."
)

LIMITS = (
    "A research and portfolio project, not clinically validated. It only works on dermoscopic "
    "images (taken with a dermatoscope), and it was only validated on images from the two centres "
    "it was trained on (Vienna and Queensland). On images from another hospital it referred most "
    f'lesions. See the <a href="{MODEL_CARD_URL}" target="_blank" rel="noopener">model card</a>.'
)


def _percent(p: float) -> str:
    """A percentage that never shows a small, non-zero chance as 0.0%."""
    return f"{100 * p:.1f}%" if p >= 0.001 else "< 0.1%"


# The bar runs from 0 to BAR_MAX. On a 0-100% axis the 7.3% threshold would sit at the
# left edge, and 5.0% vs. 7.3% (the missed melanoma example) would look the same.
BAR_MAX = 0.40


def bar_position(p: float) -> float:
    """Where probability `p` falls on the bar, in % of its width (capped at the end)."""
    return min(100.0, 100.0 * max(p, 0.0) / BAR_MAX)


def decision_card(prediction: Prediction) -> str:
    """The decision as HTML: headline, and a bar with P(cancer) and the threshold line.

    The styles (classes `badge`, `meter`, ...) live in demo.css. "Not referred" is
    deliberately grey, not green: green would read as "healthy".
    """
    p, threshold = _percent(prediction.p_cancer), _percent(prediction.threshold)
    if prediction.refer:
        headline, detail = "Refer to a dermatologist", "The probability of cancer reaches the referral threshold."
    else:
        headline, detail = "Not referred", "Below the threshold. This does not mean the lesion is benign."
    # Past the end of the axis the bar is full; "overflow" draws an arrow so it reads "more".
    fill = "fill overflow" if prediction.p_cancer > BAR_MAX else "fill"
    return (
        f'<div class="badge"><strong>{headline}</strong>{detail}</div>'
        f'<div class="meter" role="img" aria-label="Probability of cancer {p}, '
        f'referral threshold {threshold}">'
        f'<div class="{fill}" style="width: {bar_position(prediction.p_cancer):.1f}%"></div>'
        f'<div class="line" style="left: {bar_position(prediction.threshold):.1f}%">'
        f"<span>Refer from {threshold}</span></div></div>"
        f'<div class="axis"><span>0%</span><span>Probability of cancer: <b>{p.replace("<", "&lt;")}</b></span>'
        f"<span>{100 * BAR_MAX:.0f}%+</span></div>"
    )


def describe(prediction: Prediction) -> str:
    """What the decision means, in words (HTML). The headline is in `decision_card`."""
    rule = (
        "<p>The probability of cancer adds up melanoma, basal cell carcinoma and actinic keratosis / "
        f"Bowen's. The system refers every lesion at or above {_percent(prediction.threshold)}, a low "
        "bar chosen to catch about 95% of cancers.</p>"
    )
    if prediction.refer:
        return rule + (
            "<p>Most referred lesions turn out not to be cancer: the rule refers generously so that "
            "few cancers are missed.</p>"
        )
    return rule + (
        "<p>This does not mean the lesion is benign. On the test images, about 1 in 65 images the "
        "system did not refer was a cancer, and 1 in 5 on images from another hospital.</p>"
    )


def probability_bars(prediction: Prediction) -> str:
    """The 7 probabilities as small bars (HTML), most likely first.

    Deliberately no headline with the top class: on a melanoma the most likely
    class can be a benign one, and a big label would read as the diagnosis.
    """
    rows = sorted(prediction.probabilities.items(), key=lambda item: item[1], reverse=True)
    html = (
        "<p>Shown for transparency, <b>not a diagnosis</b>: the 7-class prediction is unreliable "
        "(balanced accuracy 62% on held-out images); only the referral decision was validated.</p>"
    )
    for code, p in rows:
        # Actinic keratosis is precancerous; the referral rule counts it with the cancers.
        # Said in words too, not only with the colour of the bar.
        cancer = code in CANCER_CLASSES
        html += (
            f'<div class="row{" cancer" if cancer else ""}">'
            f'<span>{DIAGNOSIS_NAMES[code]}{" <small>(counted as cancer)</small>" if cancer else ""}</span>'
            f'<div class="track"><i style="width: {100 * p:.1f}%"></i></div>'
            f'<span>{_percent(p).replace("<", "&lt;")}</span></div>'
        )
    return html


def outcome(diagnosis: str, refer: bool) -> str:
    """Whether the decision was right, for an example whose diagnosis is known."""
    if diagnosis in CANCER_CLASSES:
        return "Correctly referred." if refer else "The system missed it."
    return "A false alarm: referred, but not cancer." if refer else "Correctly not referred."


def result_card(prediction: Prediction, photo: str, diagnosis: str | None = None) -> str:
    """The whole result (HTML): photo and decision side by side, the details below.

    `photo` is an image URL or data URI; `diagnosis` is the confirmed diagnosis, known only
    for the examples. The details sit under both columns, so opening them never moves or
    stretches the photo. The warning is repeated here because MODEL_CARD.md asks for it
    next to the result.
    """
    truth = ""
    if diagnosis is not None:
        truth = (
            f'<div class="truth"><b>Confirmed diagnosis: {DIAGNOSIS_NAMES[diagnosis]}.</b> '
            f"{outcome(diagnosis, prediction.refer)}</div>"
        )
    return (
        f'<section class="result {"refer" if prediction.refer else "clear"}">'
        f'<img class="photo" src="{photo}" alt="The analysed image">'
        f'<div class="info">{decision_card(prediction)}{truth}'
        '<p class="reminder">Research demo, not a medical device.</p></div>'
        '<div class="more">'
        f"<details><summary>What does this result mean?</summary>{describe(prediction)}</details>"
        "<details><summary>Probability of each diagnosis (not a diagnosis)</summary>"
        f"{probability_bars(prediction)}</details>"
        f"<details><summary>Limits of this demo</summary><p>{LIMITS}</p></details>"
        "</div></section>"
    )


SHORT_NAMES = {"mel": "Melanoma", "bcc": "Basal cell carcinoma", "akiec": "Actinic keratosis", "nv": "Mole"}


def example_labels(diagnoses: list[str]) -> list[str]:
    """Short button names, numbered when a diagnosis repeats: Melanoma 1, Melanoma 2, ...

    They do not say what the system decided: that is revealed with the result.
    """
    labels = []
    for k, code in enumerate(diagnoses):
        name = SHORT_NAMES.get(code, DIAGNOSIS_NAMES[code])
        labels.append(f"{name} {diagnoses[: k + 1].count(code)}" if diagnoses.count(code) > 1 else name)
    return labels
