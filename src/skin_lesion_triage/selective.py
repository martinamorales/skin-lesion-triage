"""Selective prediction and referral: when should the model hand a case to a dermatologist?

Two complementary views:

* **Selective diagnosis.** The model answers only the cases it is most confident
  about and defers the rest. `risk_coverage_curve` shows the trade-off between
  *coverage* (share of cases answered) and *risk* (share of answered cases that
  are wrong); `aurc` summarises it in one number (lower is better).
* **Safety triage.** Refer every lesion whose probability of being a cancer is
  above a threshold. `threshold_for_sensitivity` picks the threshold that
  catches a target share of the cancers, and `referral_report` measures what
  that costs (share of lesions referred) and how many cancers slip through,
  with a confidence interval (`wilson_interval`).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm


def risk_coverage_curve(confidence: np.ndarray, correct: np.ndarray) -> pd.DataFrame:
    """Risk at every coverage level, answering the most confident cases first.

    Row k (k = 1..n) describes answering the k most confident cases:
    `coverage` = k / n, `risk` = share of those k that are wrong, and
    `threshold` = the confidence of the k-th case (answer if confidence >= it).
    Ties in confidence are broken by input order.
    """
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    if len(confidence) != len(correct):
        raise ValueError("confidence and correct must have the same length")
    if len(confidence) == 0:
        raise ValueError("no cases given")

    order = np.argsort(-confidence, kind="stable")  # most confident first
    answered = np.arange(1, len(order) + 1)
    errors = np.cumsum(~correct[order])
    return pd.DataFrame({
        "coverage": answered / len(order),
        "risk": errors / answered,
        "threshold": confidence[order],
    })


def aurc(confidence: np.ndarray, correct: np.ndarray) -> float:
    """Area under the risk-coverage curve: the risk averaged over all coverage levels.

    0 = never wrong. A confidence that carries no information (random order)
    gives about the plain error rate; the best possible ordering (all right
    answers first) gives the lowest value reachable for that error rate.
    """
    return float(risk_coverage_curve(confidence, correct)["risk"].mean())


def threshold_for_sensitivity(scores: np.ndarray, is_positive: np.ndarray, target: float) -> float:
    """Highest threshold that still catches at least `target` of the positives.

    Referring every case with `score >= threshold` then catches at least that
    share of the positive cases (e.g. cancers); any higher threshold would
    catch fewer. Choosing the highest such threshold avoids needless referrals.
    """
    if not 0 < target <= 1:
        raise ValueError(f"target sensitivity must be in (0, 1], got {target}")
    scores = np.asarray(scores, dtype=float)
    positive_scores = np.sort(scores[np.asarray(is_positive, dtype=bool)])[::-1]
    if len(positive_scores) == 0:
        raise ValueError("need at least one positive case")

    # Number of positives we must catch. Rounding first avoids floating-point
    # surprises: 0.07 * 100 is 7.000000000000001, whose ceiling would be 8.
    must_catch = math.ceil(round(target * len(positive_scores), 9))
    return float(positive_scores[must_catch - 1])


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Confidence interval for a proportion (e.g. a sensitivity), Wilson method.

    Better than the textbook "p ± 1.96·sqrt(p(1-p)/n)" for small n or for p near
    0 or 1: it never leaves [0, 1] and it does not collapse to zero width when
    all cases are successes.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= successes <= n:
        raise ValueError(f"successes must be between 0 and n ({n}), got {successes}")
    z = norm.ppf(1 - (1 - confidence) / 2)  # 1.96 for 95%
    p = successes / n
    denominator = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denominator
    half_width = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return max(0.0, centre - half_width), min(1.0, centre + half_width)


def referral_report(scores: np.ndarray, is_positive: np.ndarray, threshold: float) -> dict:
    """What happens if every case with `score >= threshold` is referred.

    Returns:
        referral_rate: share of all cases referred (the workload for dermatologists).
        sensitivity: share of positive cases that are referred (caught).
        sensitivity_ci: 95% Wilson confidence interval for the sensitivity.
        n_referred, n_positive, n_missed: the underlying counts.
    """
    scores = np.asarray(scores, dtype=float)
    is_positive = np.asarray(is_positive, dtype=bool)
    if len(scores) != len(is_positive):
        raise ValueError("scores and is_positive must have the same length")
    n_positive = int(is_positive.sum())
    if n_positive == 0:
        raise ValueError("need at least one positive case")

    referred = scores >= threshold
    caught = int((referred & is_positive).sum())
    return {
        "referral_rate": float(referred.mean()),
        "sensitivity": caught / n_positive,
        "sensitivity_ci": wilson_interval(caught, n_positive),
        "n_referred": int(referred.sum()),
        "n_positive": n_positive,
        "n_missed": n_positive - caught,
    }
