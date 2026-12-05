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

WARNING = (
    "**Not a medical device.** A research and portfolio project, not clinically validated. "
    "Do not use it to make decisions about anyone's health. It only works on **dermoscopic** "
    "images (taken with a dermatoscope), not phone photos, and it was only validated on images "
    "from the two centres it was trained on (Vienna and Queensland). On images from another "
    "hospital it referred most lesions. See the [model card]"
    "(https://github.com/martinamorales/skin-lesion-triage/blob/main/MODEL_CARD.md)."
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
    """The decision as an HTML card: headline, P(cancer) and a bar with the threshold line.

    The styles (classes `decision`, `refer`, `clear`, ...) live in app.py. "Not referred"
    is deliberately grey, not green: green would read as "healthy".
    """
    p, threshold = prediction.p_cancer, prediction.threshold
    kind, headline = ("refer", "Refer to a dermatologist") if prediction.refer else ("clear", "Not referred")
    # Past the end of the axis the bar is full; "overflow" draws an arrow so it reads "more".
    fill = "fill overflow" if p > BAR_MAX else "fill"
    return (
        f'<div class="decision {kind}">'
        f'<div class="headline">{headline}</div>'
        f'<div class="numbers">Probability of cancer <b>{_percent(p)}</b> · '
        f"referral threshold <b>{_percent(threshold)}</b></div>"
        f'<div class="bar" role="img" aria-label="Probability of cancer {_percent(p)}, '
        f'referral threshold {_percent(threshold)}">'
        f'<div class="{fill}" style="width: {bar_position(p):.1f}%"></div>'
        f'<div class="threshold" style="left: {bar_position(threshold):.1f}%"></div>'
        f"</div>"
        f'<div class="axis"><span>0%</span><span>{100 * BAR_MAX:.0f}%+</span></div>'
        f"</div>"
    )


def describe(prediction: Prediction) -> str:
    """What the decision means, in words (Markdown). The headline is in `decision_card`."""
    numbers = (
        f"The probability of cancer (melanoma, basal cell carcinoma or actinic keratosis / "
        f"Bowen's) is **{_percent(prediction.p_cancer)}**. The system refers every lesion at or "
        f"above **{_percent(prediction.threshold)}**, a low bar chosen to catch about 95% of cancers."
    )
    if prediction.refer:
        return (
            f"{numbers}\n\n"
            "Most referred lesions turn out not to be cancer: the rule refers generously so that "
            "few cancers are missed."
        )
    return (
        f"{numbers}\n\n"
        "This does not mean the lesion is benign. On the test images, about 1 in 65 images the "
        "system did not refer was a cancer, and 1 in 5 on images from another hospital."
    )


CANCER_CLASSES = {"mel", "bcc", "akiec"}


def probability_table(prediction: Prediction) -> str:
    """The 7 probabilities as a plain Markdown table, most likely first.

    Deliberately no headline with the top class: on a melanoma the most likely
    class can be a benign one, and a big label would read as the diagnosis.
    """
    rows = sorted(prediction.probabilities.items(), key=lambda item: item[1], reverse=True)
    lines = [
        "Probability of each diagnosis. Shown for transparency, **not a diagnosis**: the 7-class "
        "prediction is unreliable (balanced accuracy 62% on held-out images); only the referral "
        "decision was validated.",
        "",
        "| Diagnosis | Probability |",
        "|---|---|",
    ]
    for code, p in rows:
        # Actinic keratosis is precancerous; the referral rule counts it with the cancers.
        name = DIAGNOSIS_NAMES[code] + (" (counted as cancer)" if code in CANCER_CLASSES else "")
        lines.append(f"| {name} | {_percent(p)} |")
    return "\n".join(lines)
