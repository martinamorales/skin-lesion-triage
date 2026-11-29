"""Confidence intervals that respect repeated images of the same lesion.

HAM10000 often has several photos of one lesion. Those photos look alike and
share a diagnosis, so they are not independent cases: 4 photos of one melanoma
tell us little more than 1 photo. Formulas that count every image as an
independent case (like the Wilson interval) then give intervals that are too
narrow, i.e. over-confident.

`lesion_bootstrap_ci` fixes this with a *cluster bootstrap*: it builds many
pretend datasets by drawing **whole lesions** at random (with replacement,
taking all their images along), recomputes the metric on each one, and reports
the range covered by the middle `confidence` share of those results.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def lesion_bootstrap_ci(
    statistic: Callable[..., float],
    lesion_ids: np.ndarray,
    *arrays: np.ndarray,
    n_boot: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile confidence interval for `statistic(*arrays)`, resampling lesions.

    Args:
        statistic: Function that receives the resampled arrays (in the same
            order as `arrays`) and returns one number, e.g. a sensitivity.
        lesion_ids: Lesion of each row (image). Rows of the same lesion are
            always drawn together.
        *arrays: Per-image data the statistic needs (labels, scores...), one
            row per image, aligned with `lesion_ids`.
        n_boot: Number of resampled datasets.
        confidence: Coverage of the interval, between 0 and 1 (exclusive).
        seed: Random seed, so the interval is reproducible.

    Returns:
        (low, high) bounds of the interval.
    """
    if not arrays:
        raise ValueError("give at least one array for the statistic")
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be between 0 and 1 (exclusive), got {confidence}")
    lesion_ids = np.asarray(lesion_ids)
    arrays = tuple(np.asarray(a) for a in arrays)
    if any(len(a) != len(lesion_ids) for a in arrays):
        raise ValueError("lesion_ids and every array must have the same length")

    # Row positions of each lesion: rows_of[k] = images of the k-th lesion.
    codes, _ = pd.factorize(lesion_ids)
    order = np.argsort(codes, kind="stable")
    rows_of = np.split(order, np.cumsum(np.bincount(codes))[:-1])
    n_lesions = len(rows_of)

    rng = np.random.default_rng(seed)
    results = np.empty(n_boot)
    for b in range(n_boot):
        drawn = rng.integers(0, n_lesions, size=n_lesions)
        rows = np.concatenate([rows_of[k] for k in drawn])
        results[b] = statistic(*(a[rows] for a in arrays))

    if np.isnan(results).any():
        raise ValueError(
            "the statistic returned a value that is not a number (NaN) on some resamples, "
            "e.g. a sensitivity on a resample without positive cases"
        )
    tail = (1 - confidence) / 2
    low, high = np.quantile(results, [tail, 1 - tail])
    return float(low), float(high)
