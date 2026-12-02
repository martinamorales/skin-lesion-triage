"""Pick the example images shown in the demo, reproducibly.

    uv run python scripts/pick_examples.py

One HAM10000 **test** image per situation (a referred melanoma, a missed
melanoma, a referred basal cell carcinoma and actinic keratosis, a cleared and a
referred nevus), drawn at random (fixed seed) within each group, so the examples
show the system's failures as well as its successes without being hand-picked.
Copies the images to examples/ and writes examples/examples.csv. HAM10000 is
CC BY-NC 4.0: shared here for non-commercial use, with attribution (examples/README.md).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from skin_lesion_triage.download import DEFAULT_DATA_DIR
from skin_lesion_triage.embeddings import load_embeddings
from skin_lesion_triage.portable import load_triage
from skin_lesion_triage.splits import make_splits

OUT = Path("examples")
CASES = [  # (diagnosis, referred?, caption)
    ("mel", True, "Melanoma, referred"),
    ("mel", False, "Melanoma, missed (not referred)"),
    ("bcc", True, "Basal cell carcinoma, referred"),
    ("akiec", True, "Actinic keratosis / Bowen's, referred"),
    ("nv", False, "Nevus, not referred"),
    ("nv", True, "Nevus, referred (false alarm)"),
]


def main() -> None:
    ham = make_splits(pd.read_csv(DEFAULT_DATA_DIR / "HAM10000_metadata.csv"))
    test = ham[ham["split"] == "test"].copy()
    ids, embeddings = load_embeddings(Path("data/embeddings/dinov2.npz"))
    triage = load_triage("models/triage_v1.json")
    X = embeddings[[ids.index(i) for i in test["image_id"]]]
    proba = triage.predict_proba(X)
    test["p_cancer"] = triage.p_cancer(proba)
    test["referred"] = triage.refer(proba)

    OUT.mkdir(exist_ok=True)
    rows = []
    for k, (dx, referred, caption) in enumerate(CASES):
        group = test[(test["dx"] == dx) & (test["referred"] == referred)]
        row = group.sample(1, random_state=k).iloc[0]
        filename = f"{k + 1}_{row['image_id']}.jpg"
        shutil.copyfile(DEFAULT_DATA_DIR / "images" / f"{row['image_id']}.jpg", OUT / filename)
        rows.append({
            "file": filename,
            "image_id": row["image_id"],
            "diagnosis": dx,
            "confirmed_by": row["dx_type"],
            "referred": bool(referred),
            "p_cancer": round(float(row["p_cancer"]), 4),
            "caption": caption,
            "group_size": len(group),
        })
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "examples.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
