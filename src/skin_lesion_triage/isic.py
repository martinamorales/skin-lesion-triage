"""Download BCN20000 from the ISIC Archive, for external validation.

BCN20000 holds dermoscopic images from the Hospital Clínic de Barcelona: same kind
of images as HAM10000 (dermoscopy) but another hospital, other devices and other
patients. It tests whether the triage rule still works outside the data it was
built on.

Usage (from the repository root):

    uv run python -m skin_lesion_triage.isic

The images are licensed CC BY-NC by the ISIC Archive and are not redistributed:
they are downloaded on demand into `data/bcn20000/` (gitignored).
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ISIC_SEARCH_URL = "https://api.isic-archive.com/api/v2/images/search/"
BCN20000_COLLECTION = 249
USER_AGENT = "skin-lesion-triage/0.1 (ISIC downloader)"
DEFAULT_DATA_DIR = Path("data") / "bcn20000"
TIMEOUT = 60  # seconds

# The seven HAM10000 classes: the only ones the model was trained on.
SEEN_LABELS = {"akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"}
# Every cancer, including types absent from HAM10000. The triage rule must refer
# them all. Actinic keratosis counts as in HAM10000 ("akiec" includes Bowen's
# disease, an early squamous cell carcinoma).
CANCER_LABELS = {"mel", "bcc", "akiec", "scc", "mel_metastasis"}

# ISIC diagnosis hierarchy (diagnosis_2, diagnosis_3) -> our label. Only the
# combinations present in BCN20000; anything else raises instead of being guessed.
BCN_DIAGNOSES = {
    ("Benign melanocytic proliferations", "Nevus"): "nv",
    ("Malignant melanocytic proliferations (Melanoma)", "Melanoma, NOS"): "mel",
    ("Malignant melanocytic proliferations (Melanoma)", "Melanoma metastasis"): "mel_metastasis",
    ("Benign epidermal proliferations", "Seborrheic keratosis"): "bkl",
    ("Benign epidermal proliferations", "Solar lentigo"): "bkl",
    ("Benign soft tissue proliferations - Fibro-histiocytic", "Dermatofibroma"): "df",
    ("Benign soft tissue proliferations - Fibro-histiocytic", "Scar"): "scar",
    ("Benign soft tissue proliferations - Vascular", None): "vasc",
    ("Indeterminate epidermal proliferations", "Solar or actinic keratosis"): "akiec",
    ("Malignant adnexal epithelial proliferations - Follicular", "Basal cell carcinoma"): "bcc",
    ("Malignant epidermal proliferations", "Squamous cell carcinoma, NOS"): "scc",
}

_REQUIRED_COLUMNS = ["lesion_id", "diagnosis_1", "diagnosis_2", "diagnosis_3"]


def _open(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(request, timeout=TIMEOUT)


def fetch_collection_metadata(collection: int, page_size: int = 100) -> pd.DataFrame:
    """Metadata of every image in an ISIC collection, one row per image.

    The API returns the images in pages; each page links to the next one. Columns:
    `image_id`, `image_url`, `image_size` (bytes, as reported by the API: stale, do not use it to check downloads), `license`, `attribution`,
    `image_type`, plus every clinical field (`lesion_id`, `diagnosis_1`...).
    """
    url = f"{ISIC_SEARCH_URL}?collections={collection}&limit={page_size}"
    rows = []
    while url:
        with _open(url) as response:
            data = json.load(response)
        for record in data["results"]:
            full = record["files"]["full"]
            metadata = record.get("metadata", {})
            rows.append({
                "image_id": record["isic_id"],
                "image_url": full["url"],
                "image_size": full["size"],
                "license": record.get("copyright_license"),
                "attribution": record.get("attribution"),
                "image_type": metadata.get("acquisition", {}).get("image_type"),
                **metadata.get("clinical", {}),
            })
        url = data.get("next")

    meta = pd.DataFrame(rows)
    for column in _REQUIRED_COLUMNS:  # images without a diagnosis lack these fields
        if column not in meta:
            meta[column] = None
    return meta


def map_bcn_diagnosis(metadata: pd.DataFrame) -> pd.DataFrame:
    """Keep the images with a diagnosis and add our label in a `dx` column.

    Raises:
        ValueError: for a diagnosis not listed in `BCN_DIAGNOSES`.
    """
    labelled = metadata[metadata["diagnosis_1"].notna()].copy()

    def key(value):
        return None if pd.isna(value) else value

    pairs = [(key(d2), key(d3)) for d2, d3 in zip(labelled["diagnosis_2"], labelled["diagnosis_3"])]
    unknown = sorted({str(p) for p in pairs if p not in BCN_DIAGNOSES})
    if unknown:
        raise ValueError(f"unknown BCN20000 diagnoses (add them to BCN_DIAGNOSES): {unknown}")

    labelled["dx"] = [BCN_DIAGNOSES[p] for p in pairs]
    return labelled.reset_index(drop=True)


def _download_one(url: str, target: Path) -> None:
    """Download to a `.part` file, check it is complete, then rename to the final name.

    Completeness is checked against the `Content-Length` the server sends, not the
    `image_size` of the ISIC API: those API sizes are stale (the served files are
    3,179 bytes larger), so checking against them rejects every image.
    """
    tmp = target.with_name(target.name + ".part")
    try:
        with _open(url) as response:
            announced = response.headers.get("Content-Length")
            content = response.read()
        if announced is not None and len(content) != int(announced):
            raise ValueError(f"incomplete transfer: {len(content)} of {announced} bytes")
        tmp.write_bytes(content)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def download_images(metadata: pd.DataFrame, images_dir: Path, max_workers: int = 16) -> int:
    """Download each image to `<images_dir>/<image_id>.jpg`, several at a time.

    Images already on disk are skipped: a final file name only appears once its
    download is complete, so an existing file is a complete one.

    The first image is downloaded alone as a probe: if it fails, the run stops at
    once (a systematic problem would make every image fail). After that, a failed
    image does not stop the others; failures are reported together at the end.

    Returns the number of images downloaded.

    Raises:
        RuntimeError: listing the images that could not be downloaded.
    """
    images_dir = Path(images_dir)
    images_dir.mkdir(parents=True, exist_ok=True)
    todo = [
        (image_id, url, images_dir / f"{image_id}.jpg")
        for image_id, url in zip(metadata["image_id"], metadata["image_url"])
        if not (images_dir / f"{image_id}.jpg").exists()
    ]

    def attempt(job):
        image_id, url, target = job
        try:
            _download_one(url, target)
            return None
        except Exception as error:  # report every failure, not just the first
            return f"{image_id} ({error})"

    if not todo:
        return 0
    probe = attempt(todo[0])
    if probe is not None:
        raise RuntimeError(f"the first download failed, stopping: {probe}")

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        failures = sorted(f for f in pool.map(attempt, todo[1:]) if f is not None)
    if failures:
        raise RuntimeError(f"{len(failures)} images could not be downloaded: {failures[:20]}")
    return len(todo)


def download_bcn20000(data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Fetch the BCN20000 metadata, keep the labelled images and download them.

    Saves `metadata.csv` (with our `dx` label) and `images/` inside `data_dir`.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    meta = map_bcn_diagnosis(fetch_collection_metadata(BCN20000_COLLECTION))
    meta.to_csv(data_dir / "metadata.csv", index=False)
    print(f"{len(meta):,} labelled images from {meta['lesion_id'].nunique():,} lesions")
    n = download_images(meta, data_dir / "images")
    print(f"Downloaded {n:,} new images into {data_dir / 'images'}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help=f"where to store the dataset (default: {DEFAULT_DATA_DIR})")
    download_bcn20000(parser.parse_args().data_dir)


if __name__ == "__main__":
    main()
