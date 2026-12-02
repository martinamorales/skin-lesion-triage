"""Tests for the image -> referral decision pipeline used by the demo.

A fake encoder stands in for DINOv2, so the tests need no PyTorch and no download.
It turns each image into 2 numbers (the synthetic triage system of conftest.py
expects 2 features) and remembers what it received.
"""

import numpy as np
import pytest
from PIL import Image

from skin_lesion_triage.portable import export_triage, triage_from_dict
from skin_lesion_triage.predict import Prediction, TriagePredictor


class FakeEncoder:
    """Embeds an image as its mean red and mean green value, scaled to the training clouds."""

    def __init__(self, n_features=2):
        self.n_features = n_features
        self.received = []

    def __call__(self, images):
        self.received.extend(images)
        rows = []
        for img in images:
            pixels = np.asarray(img, dtype=float)
            red, green = pixels[..., 0].mean(), pixels[..., 1].mean()
            rows.append([4 * red / 255, 4 * green / 255][: self.n_features] + [0.0] * (self.n_features - 2))
        return np.array(rows)


@pytest.fixture
def portable(triage):
    return triage_from_dict(export_triage(triage, embedding_model="fake"))


@pytest.fixture
def predictor(portable):
    return TriagePredictor(FakeEncoder(), portable, encoder_name="fake")


def solid(color, mode="RGB"):
    return Image.new(mode, (8, 8), color)


def test_prediction_matches_the_triage_system(predictor, portable):
    # A red image lands on the "bcc" cloud (x = 4, y = 0): clearly a cancer, referred.
    image = solid((255, 0, 0))
    result = predictor(image)
    proba = portable.predict_proba([[4.0, 0.0]])[0]

    assert isinstance(result, Prediction)
    assert result.refer
    assert result.p_cancer == pytest.approx(portable.p_cancer(proba[None, :])[0])
    assert result.probabilities == pytest.approx(dict(zip(portable.classes, proba)))
    assert result.threshold == portable.threshold


def test_benign_looking_image_is_not_referred(predictor):
    # A black image lands on the "nv" cloud (0, 0).
    result = predictor(solid((0, 0, 0)))

    assert not result.refer
    assert result.p_cancer < result.threshold


def test_probabilities_cover_every_class_and_sum_to_one(predictor, portable):
    result = predictor(solid((120, 60, 0)))

    assert list(result.probabilities) == portable.classes
    assert sum(result.probabilities.values()) == pytest.approx(1.0)


@pytest.mark.parametrize("mode, color", [("RGBA", (255, 0, 0, 128)), ("L", 200), ("P", 3)])
def test_images_reach_the_encoder_as_rgb(portable, mode, color):
    # The embeddings were computed on RGB images: PNGs with transparency, greyscale
    # or palette images must be converted the same way first.
    encoder = FakeEncoder()
    TriagePredictor(encoder, portable, encoder_name="fake")(solid(color, mode))

    assert encoder.received[0].mode == "RGB"


def test_a_different_encoder_is_rejected(portable):
    # The 768 numbers of another image model would mean something else entirely.
    with pytest.raises(ValueError, match="fake"):
        TriagePredictor(FakeEncoder(), portable, encoder_name="biomedclip")


def test_embedding_of_the_wrong_size_is_rejected(portable):
    predictor = TriagePredictor(FakeEncoder(n_features=3), portable, encoder_name="fake")
    with pytest.raises(ValueError, match="features"):
        predictor(solid((255, 0, 0)))
