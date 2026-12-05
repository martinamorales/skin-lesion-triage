"""From one dermoscopic image to a referral decision: the pipeline behind the demo.

    image --(RGB)--> encoder (DINOv2) --> 768 numbers --> portable triage system
          --> probabilities for 7 diagnoses --> P(cancer) --> refer or not

The image is prepared exactly as for the embeddings the system was trained on
(`embeddings.load_image`: open and convert to RGB, nothing else); any extra step
would show the model images unlike the ones it learned from.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from skin_lesion_triage.embeddings import Encoder
from skin_lesion_triage.portable import PortableTriage, load_triage

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "triage_v1.json"


@dataclass(frozen=True)
class Prediction:
    """What the system says about one image."""

    refer: bool  # send to a dermatologist?
    p_cancer: float  # P(melanoma) + P(basal cell carcinoma) + P(actinic keratosis / Bowen's)
    threshold: float  # refer when p_cancer >= threshold
    probabilities: dict[str, float]  # one per diagnosis, in the system's class order


class TriagePredictor:
    """An image encoder plus the frozen triage system, checked to belong together."""

    def __init__(self, encoder: Encoder, triage: PortableTriage, encoder_name: str) -> None:
        if encoder_name != triage.embedding_model:
            raise ValueError(
                f"the triage system expects {triage.embedding_model!r} embeddings, "
                f"but the encoder is {encoder_name!r}"
            )
        self.encoder = encoder
        self.triage = triage

    def __call__(self, image: Image.Image) -> Prediction:
        embedding = self.encoder([image.convert("RGB")])
        proba = self.triage.predict_proba(embedding)
        p_cancer = float(self.triage.p_cancer(proba)[0])
        return Prediction(
            refer=bool(self.triage.refer(proba)[0]),
            p_cancer=p_cancer,
            threshold=self.triage.threshold,
            probabilities={c: float(p) for c, p in zip(self.triage.classes, proba[0])},
        )


def load_predictor(model_path: str | Path = DEFAULT_MODEL_PATH, device: str | None = None) -> TriagePredictor:
    """The real pipeline: DINOv2 at its pinned version plus `models/triage_v1.json`.

    Needs the `embeddings` dependency group (PyTorch, transformers); the first call
    downloads DINOv2 (~350 MB).
    """
    from skin_lesion_triage.encoders import get_encoder

    triage = load_triage(model_path)
    return TriagePredictor(get_encoder(triage.embedding_model, device=device), triage,
                           encoder_name=triage.embedding_model)
