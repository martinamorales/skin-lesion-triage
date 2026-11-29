"""Tests for the ISIC Archive client (BCN20000, the external validation dataset).

Like test_download.py, these tests never touch the network: `urlopen` is replaced
by a fake that serves canned API pages and image bytes from memory.
"""

import io
import json

import pandas as pd
import pytest

from skin_lesion_triage import isic
from skin_lesion_triage.isic import (
    CANCER_LABELS,
    SEEN_LABELS,
    download_images,
    fetch_collection_metadata,
    map_bcn_diagnosis,
)

# ---------------------------------------------------------------------------
# A fake ISIC API
# ---------------------------------------------------------------------------


def api_image(isic_id, clinical=None, size=4):
    """One record shaped like the ISIC API v2 `results` entries."""
    return {
        "isic_id": isic_id,
        "copyright_license": "CC-BY-NC",
        "attribution": "Hospital Clínic de Barcelona",
        "files": {"full": {"url": f"https://images.test/{isic_id}.jpg", "size": size}},
        "metadata": {
            "acquisition": {"image_type": "dermoscopic"},
            "clinical": clinical if clinical is not None else {},
        },
    }


def fake_urlopen(routes, calls=None):
    """Serve `routes[url]` (bytes, or an Exception to raise) and record each request."""

    def urlopen(request, timeout=None):
        url = request.full_url
        if calls is not None:
            calls.append(request)
        response = routes[url]
        if isinstance(response, Exception):
            raise response
        return io.BytesIO(response)

    return urlopen


def page(results, next_url=None):
    return json.dumps({"results": results, "next": next_url}).encode()


FIRST_PAGE = isic.ISIC_SEARCH_URL + "?collections=249&limit=100"


# ---------------------------------------------------------------------------
# Fetching the metadata of a collection
# ---------------------------------------------------------------------------


def test_fetch_follows_every_page(monkeypatch):
    second = "https://api.test/page2"
    routes = {
        FIRST_PAGE: page([api_image("ISIC_1"), api_image("ISIC_2")], next_url=second),
        second: page([api_image("ISIC_3")]),
    }
    monkeypatch.setattr(isic.urllib.request, "urlopen", fake_urlopen(routes))

    meta = fetch_collection_metadata(249)

    assert meta["image_id"].tolist() == ["ISIC_1", "ISIC_2", "ISIC_3"]


def test_fetch_filters_by_collection_and_identifies_itself(monkeypatch):
    calls = []
    routes = {FIRST_PAGE: page([api_image("ISIC_1")])}
    monkeypatch.setattr(isic.urllib.request, "urlopen", fake_urlopen(routes, calls))

    fetch_collection_metadata(249)

    assert "collections=249" in calls[0].full_url
    assert calls[0].get_header("User-agent") == isic.USER_AGENT


def test_fetch_flattens_the_fields_we_need(monkeypatch):
    clinical = {
        "diagnosis_1": "Malignant",
        "diagnosis_2": "Malignant melanocytic proliferations (Melanoma)",
        "diagnosis_3": "Melanoma, NOS",
        "lesion_id": "IL_0000001",
        "age_approx": 55,
    }
    routes = {FIRST_PAGE: page([api_image("ISIC_1", clinical, size=1234)])}
    monkeypatch.setattr(isic.urllib.request, "urlopen", fake_urlopen(routes))

    row = fetch_collection_metadata(249).iloc[0]

    assert row["image_url"] == "https://images.test/ISIC_1.jpg"
    assert row["image_size"] == 1234
    assert row["license"] == "CC-BY-NC"
    assert row["lesion_id"] == "IL_0000001"
    assert row["diagnosis_3"] == "Melanoma, NOS"
    assert row["image_type"] == "dermoscopic"


def test_fetch_keeps_images_without_a_diagnosis_as_missing_values(monkeypatch):
    # The private challenge test images come without any diagnosis.
    routes = {FIRST_PAGE: page([api_image("ISIC_1", {"lesion_id": "IL_1"})])}
    monkeypatch.setattr(isic.urllib.request, "urlopen", fake_urlopen(routes))

    meta = fetch_collection_metadata(249)

    assert meta["diagnosis_1"].isna().all()


# ---------------------------------------------------------------------------
# Translating the ISIC diagnosis hierarchy into our labels
# ---------------------------------------------------------------------------

BENIGN, MALIGNANT, INDETERMINATE = "Benign", "Malignant", "Indeterminate"

# (diagnosis_1, diagnosis_2, diagnosis_3) as written in BCN20000 -> our label.
KNOWN = [
    (BENIGN, "Benign melanocytic proliferations", "Nevus", "nv"),
    (MALIGNANT, "Malignant melanocytic proliferations (Melanoma)", "Melanoma, NOS", "mel"),
    (MALIGNANT, "Malignant melanocytic proliferations (Melanoma)", "Melanoma metastasis",
     "mel_metastasis"),
    (BENIGN, "Benign epidermal proliferations", "Seborrheic keratosis", "bkl"),
    (BENIGN, "Benign epidermal proliferations", "Solar lentigo", "bkl"),
    (BENIGN, "Benign soft tissue proliferations - Fibro-histiocytic", "Dermatofibroma", "df"),
    (BENIGN, "Benign soft tissue proliferations - Fibro-histiocytic", "Scar", "scar"),
    (BENIGN, "Benign soft tissue proliferations - Vascular", None, "vasc"),
    (INDETERMINATE, "Indeterminate epidermal proliferations", "Solar or actinic keratosis", "akiec"),
    (MALIGNANT, "Malignant adnexal epithelial proliferations - Follicular",
     "Basal cell carcinoma", "bcc"),
    (MALIGNANT, "Malignant epidermal proliferations", "Squamous cell carcinoma, NOS", "scc"),
]


def metadata_rows(rows):
    return pd.DataFrame(
        [{"image_id": f"ISIC_{i}", "lesion_id": f"IL_{i}", "diagnosis_1": d1,
          "diagnosis_2": d2, "diagnosis_3": d3} for i, (d1, d2, d3) in enumerate(rows)]
    )


@pytest.mark.parametrize("d1, d2, d3, expected", KNOWN)
def test_every_bcn_diagnosis_maps_to_the_right_label(d1, d2, d3, expected):
    mapped = map_bcn_diagnosis(metadata_rows([(d1, d2, d3)]))

    assert mapped["dx"].tolist() == [expected]


def test_images_without_a_diagnosis_are_dropped():
    meta = metadata_rows([(BENIGN, "Benign melanocytic proliferations", "Nevus"),
                          (None, None, None)])

    mapped = map_bcn_diagnosis(meta)

    assert mapped["image_id"].tolist() == ["ISIC_0"]


def test_an_unknown_diagnosis_raises_instead_of_being_guessed():
    # If ISIC adds a new diagnosis, we want to hear about it, not mislabel it silently.
    meta = metadata_rows([(MALIGNANT, "Malignant something new", "Merkel cell carcinoma")])

    with pytest.raises(ValueError, match="Merkel cell carcinoma"):
        map_bcn_diagnosis(meta)


def test_mapping_does_not_modify_its_input():
    meta = metadata_rows([(BENIGN, "Benign melanocytic proliferations", "Nevus"),
                          (None, None, None)])
    before = meta.copy()

    map_bcn_diagnosis(meta)

    pd.testing.assert_frame_equal(meta, before)


def test_seen_labels_are_exactly_the_ham10000_classes():
    assert SEEN_LABELS == {"akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"}


def test_cancer_labels_include_the_types_the_model_never_saw():
    # The triage rule must refer every cancer, also those absent from HAM10000.
    assert CANCER_LABELS == {"mel", "bcc", "akiec", "scc", "mel_metastasis"}
    assert "scar" not in CANCER_LABELS


# ---------------------------------------------------------------------------
# Downloading the images
# ---------------------------------------------------------------------------


def image_table(sizes):
    return pd.DataFrame({
        "image_id": list(sizes),
        "image_url": [f"https://images.test/{i}.jpg" for i in sizes],
        "image_size": list(sizes.values()),
    })


def test_download_writes_one_jpg_per_image(tmp_path, monkeypatch):
    routes = {"https://images.test/ISIC_1.jpg": b"abcd", "https://images.test/ISIC_2.jpg": b"xyz"}
    monkeypatch.setattr(isic.urllib.request, "urlopen", fake_urlopen(routes))

    n = download_images(image_table({"ISIC_1": 4, "ISIC_2": 3}), tmp_path)

    assert n == 2
    assert (tmp_path / "ISIC_1.jpg").read_bytes() == b"abcd"
    assert (tmp_path / "ISIC_2.jpg").read_bytes() == b"xyz"


def test_download_skips_images_already_on_disk(tmp_path, monkeypatch):
    (tmp_path / "ISIC_1.jpg").write_bytes(b"abcd")

    def no_network(request, timeout=None):
        raise AssertionError("should not download an existing image")

    monkeypatch.setattr(isic.urllib.request, "urlopen", no_network)

    assert download_images(image_table({"ISIC_1": 4}), tmp_path) == 0


def test_a_truncated_image_on_disk_is_downloaded_again(tmp_path, monkeypatch):
    (tmp_path / "ISIC_1.jpg").write_bytes(b"ab")  # 2 bytes, but the API says 4
    routes = {"https://images.test/ISIC_1.jpg": b"abcd"}
    monkeypatch.setattr(isic.urllib.request, "urlopen", fake_urlopen(routes))

    assert download_images(image_table({"ISIC_1": 4}), tmp_path) == 1
    assert (tmp_path / "ISIC_1.jpg").read_bytes() == b"abcd"


def test_failures_are_reported_after_the_other_images_are_saved(tmp_path, monkeypatch):
    routes = {
        "https://images.test/ISIC_1.jpg": b"abcd",
        "https://images.test/ISIC_2.jpg": OSError("connection reset"),
        "https://images.test/ISIC_3.jpg": b"ab",  # incomplete: API says 4 bytes
    }
    monkeypatch.setattr(isic.urllib.request, "urlopen", fake_urlopen(routes))

    with pytest.raises(RuntimeError, match="ISIC_2.*ISIC_3|ISIC_3.*ISIC_2"):
        download_images(image_table({"ISIC_1": 4, "ISIC_2": 4, "ISIC_3": 4}), tmp_path)

    assert (tmp_path / "ISIC_1.jpg").read_bytes() == b"abcd"
    # A failed image leaves nothing behind, not even a temporary file.
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ISIC_1.jpg"]


def test_a_crash_while_writing_leaves_no_partial_file(tmp_path, monkeypatch):
    # E.g. the disk fills up halfway through writing the image.
    routes = {"https://images.test/ISIC_1.jpg": b"abcd"}
    monkeypatch.setattr(isic.urllib.request, "urlopen", fake_urlopen(routes))
    real_write_bytes = isic.Path.write_bytes

    def crash_mid_write(self, data):
        real_write_bytes(self, data[:2])
        raise OSError("No space left on device")

    monkeypatch.setattr(isic.Path, "write_bytes", crash_mid_write)

    with pytest.raises(RuntimeError, match="ISIC_1"):
        download_images(image_table({"ISIC_1": 4}), tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_download_needs_no_network_when_there_is_nothing_to_do(tmp_path):
    assert download_images(image_table({}), tmp_path) == 0
    assert list(tmp_path.iterdir()) == []
