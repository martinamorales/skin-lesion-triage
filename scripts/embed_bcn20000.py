"""Compute DINOv2 embeddings for BCN20000, resumable.

    uv run --group embeddings python scripts/embed_bcn20000.py

Uses exactly the same encoder as notebook 02 (HAM10000), so the vectors are
comparable. Images are processed in chunks of 1,000; each finished chunk is saved
under `data/embeddings/bcn20000_chunks/`, so an interrupted run (laptop asleep,
Colab disconnect) resumes where it stopped. When all chunks exist they are merged
into `data/embeddings/bcn20000_dinov2.npz`.

On a GPU this takes a few minutes; on a 4-core laptop CPU about 2.5 hours.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from skin_lesion_triage.embeddings import compute_embeddings, load_embeddings, save_embeddings
from skin_lesion_triage.encoders import get_encoder

DATA_DIR = Path("data/bcn20000")
OUT_DIR = Path("data/embeddings")
CHUNK = 1000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default=None, help="cpu or cuda (default: best available)")
    args = parser.parse_args()

    image_ids = pd.read_csv(DATA_DIR / "metadata.csv")["image_id"].tolist()
    chunk_dir = OUT_DIR / "bcn20000_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    encoder = get_encoder("dinov2", device=args.device)

    n_chunks = -(-len(image_ids) // CHUNK)
    start_time = time.time()
    for k in range(n_chunks):
        path = chunk_dir / f"chunk_{k:03d}.npz"
        if path.exists():
            continue
        ids = image_ids[k * CHUNK : (k + 1) * CHUNK]
        embeddings = compute_embeddings(ids, DATA_DIR / "images", encoder, batch_size=32)
        tmp = path.with_name(path.stem + "_part.npz")
        save_embeddings(tmp, ids, embeddings)
        tmp.replace(path)
        minutes = (time.time() - start_time) / 60
        print(f"chunk {k + 1}/{n_chunks} done ({minutes:.0f} min elapsed)", flush=True)

    all_ids, all_embeddings = [], []
    for k in range(n_chunks):
        ids, embeddings = load_embeddings(chunk_dir / f"chunk_{k:03d}.npz")
        all_ids += ids
        all_embeddings.append(embeddings)
    assert all_ids == image_ids, "chunks do not match the metadata order"
    out = OUT_DIR / "bcn20000_dinov2.npz"
    save_embeddings(out, all_ids, np.concatenate(all_embeddings))
    print(f"Saved {len(all_ids):,} embeddings to {out}")


if __name__ == "__main__":
    main()
