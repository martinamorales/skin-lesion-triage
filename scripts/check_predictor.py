"""Check the demo pipeline on real images against the stored embeddings.

    uv run --group embeddings python scripts/check_predictor.py [n_images]

Runs `load_predictor` (DINOv2 at its pinned version + models/triage_v1.json) on
HAM10000 test images, half of them cancers, and compares with the embeddings
computed in notebook 02. If the image preparation or the model version differed,
the embeddings would not match. Needs the HAM10000 images and embeddings in data/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from skin_lesion_triage.download import DEFAULT_DATA_DIR
from skin_lesion_triage.embeddings import load_embeddings, load_image
from skin_lesion_triage.predict import load_predictor
from skin_lesion_triage.splits import make_splits


def main(n_images: int = 60) -> None:
    ham = make_splits(pd.read_csv(DEFAULT_DATA_DIR / "HAM10000_metadata.csv"))
    test = ham[ham["split"] == "test"]
    cancer = test["dx"].isin(["mel", "bcc", "akiec"])
    sample = pd.concat([
        test[cancer].sample(n_images // 2, random_state=0),
        test[~cancer].sample(n_images - n_images // 2, random_state=0),
    ])

    ids, stored = load_embeddings(Path("data/embeddings/dinov2.npz"))
    stored = stored[[ids.index(i) for i in sample["image_id"]]]

    predictor = load_predictor(device="cpu")
    images = [load_image(DEFAULT_DATA_DIR / "images", i) for i in sample["image_id"]]
    fresh = np.vstack([predictor.encoder([img]) for img in images])

    cosine = (fresh * stored).sum(1) / np.linalg.norm(fresh, axis=1) / np.linalg.norm(stored, axis=1)
    triage = predictor.triage
    p_fresh = triage.p_cancer(triage.predict_proba(fresh))
    p_stored = triage.p_cancer(triage.predict_proba(stored))
    results = [predictor(img) for img in images]

    print(f"{len(sample)} HAM10000 test images ({cancer.loc[sample.index].sum()} cancers)")
    print(f"embedding cosine, fresh vs stored: min {cosine.min():.6f}")
    print(f"largest embedding difference: {np.abs(fresh - stored).max():.1e}")
    print(f"largest P(cancer) difference: {np.abs(p_fresh - p_stored).max():.1e}")
    same = all(r.refer == s for r, s in zip(results, triage.refer(triage.predict_proba(stored))))
    print(f"same referral decision for every image: {same}")
    if not same or cosine.min() < 0.9999:
        raise SystemExit("the demo pipeline does not reproduce the stored embeddings")


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
