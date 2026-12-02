"""Export the frozen triage system to `models/triage_v1.json` for the demo.

    uv run python scripts/export_model.py

Rebuilds the system exactly as notebooks 06 and 07 do (training split only, the
settings of `configs/frozen_config.json`), checks that it still reproduces the
HAM10000 test result of notebook 06, writes the portable file, reads it back and
checks that the file gives the same decisions. Needs the HAM10000 metadata and
DINOv2 embeddings in data/ (see notebook 02).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from skin_lesion_triage.baseline import join_embeddings
from skin_lesion_triage.download import DEFAULT_DATA_DIR, HAM10000_FILES, download_file
from skin_lesion_triage.embeddings import load_embeddings
from skin_lesion_triage.frozen import build_frozen_triage
from skin_lesion_triage.portable import load_triage, save_triage
from skin_lesion_triage.splits import make_splits

CONFIG = Path("configs/frozen_config.json")
OUTPUT = Path("models/triage_v1.json")
EXPECTED_TEST_RESULT = (268, 279)  # cancers referred / cancers, notebook 06


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    frozen = json.loads(CONFIG.read_text(encoding="utf-8"))

    metadata_entry = next(f for f in HAM10000_FILES if f.filename.endswith(".csv"))
    metadata_file = download_file(metadata_entry, DEFAULT_DATA_DIR)
    embeddings_file = Path("data/embeddings") / f"{frozen['embedding_model']}.npz"
    if sha256(metadata_file) != frozen["input_sha256"]["metadata"]:
        raise SystemExit("HAM10000 metadata differs from the frozen one")
    if sha256(embeddings_file) != frozen["input_sha256"]["embeddings"]:
        raise SystemExit("embeddings differ from the frozen ones")

    ham = make_splits(pd.read_csv(metadata_file))
    image_ids, embeddings = load_embeddings(embeddings_file)
    X = join_embeddings(ham, image_ids, embeddings)
    y = ham["dx"].to_numpy()
    train = (ham["split"] == "train").to_numpy()
    test = (ham["split"] == "test").to_numpy()

    triage = build_frozen_triage(frozen, X[train], y[train])
    is_cancer = np.isin(y[test], triage.cancer_classes)

    def test_result(system) -> tuple[int, int]:
        referred = system.refer(system.predict_proba(X[test]))
        return int(referred[is_cancer].sum()), int(is_cancer.sum())

    if test_result(triage) != EXPECTED_TEST_RESULT:
        raise SystemExit(f"rebuilt system gives {test_result(triage)}, expected {EXPECTED_TEST_RESULT}")

    OUTPUT.parent.mkdir(exist_ok=True)
    save_triage(triage, OUTPUT, embedding_model=frozen["embedding_model"])
    portable = load_triage(OUTPUT)

    if test_result(portable) != EXPECTED_TEST_RESULT:
        raise SystemExit(f"exported file gives {test_result(portable)}, expected {EXPECTED_TEST_RESULT}")
    gap = np.abs(portable.predict_proba(X) - triage.predict_proba(X)).max()
    same = np.array_equal(portable.refer(portable.predict_proba(X)), triage.refer(triage.predict_proba(X)))
    if not same:
        raise SystemExit("exported file changes some referral decision")

    print(f"Wrote {OUTPUT} ({OUTPUT.stat().st_size / 1024:.0f} KB)")
    print(f"HAM10000 test: {test_result(portable)[0]} of {test_result(portable)[1]} cancers referred, as in notebook 06")
    # The gap comes from scikit-learn computing partly in float32 on float32 embeddings
    # (see portable.py); it is harmless while it stays far below the closest margin.
    margin = np.abs(portable.p_cancer(portable.predict_proba(X)) - portable.threshold).min()
    print(f"All {len(X):,} HAM10000 images: same decisions; largest probability gap {gap:.1e}, "
          f"closest image to the threshold {margin:.1e}")


if __name__ == "__main__":
    main()
