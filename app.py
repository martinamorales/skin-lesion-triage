"""Interactive demo: upload a dermoscopic image, see the triage decision.

    uv run --group embeddings --group demo python app.py

Then open http://127.0.0.1:7860. The first start downloads DINOv2 (~350 MB).
All the logic lives in the package (predict.py, demo_text.py); this file is only
the interface. Hugging Face Spaces runs this same file.
"""

from __future__ import annotations

import csv
from pathlib import Path

import gradio as gr

from skin_lesion_triage.demo_text import WARNING, describe, readable_probabilities
from skin_lesion_triage.predict import load_predictor

HERE = Path(__file__).resolve().parent
predictor = load_predictor(HERE / "models" / "triage_v1.json")  # loaded once, when the app starts

with open(HERE / "examples" / "examples.csv", encoding="utf-8") as f:
    EXAMPLES = list(csv.DictReader(f))

EXAMPLES_NOTE = (
    "Six images from the HAM10000 test split, drawn at random within each group, mistakes "
    "included. HAM10000 (Tschandl et al., *Sci. Data* 2018, "
    "[doi:10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161)) is licensed "
    "[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): the images are shown for "
    "non-commercial use only, with attribution."
)


def analyse(image):
    if image is None:
        return "Upload a dermoscopic image first.", None
    result = predictor(image)
    return describe(result), readable_probabilities(result)


with gr.Blocks(title="Skin lesion triage") as demo:
    gr.Markdown(
        "# Skin lesion triage\n"
        "Should this lesion be seen by a dermatologist? The model gives a probability of cancer "
        "and refers the lesion when it is above a low threshold, chosen to miss as few cancers "
        "as possible."
    )
    gr.Markdown(WARNING)
    with gr.Row():
        with gr.Column():
            image = gr.Image(type="pil", label="Dermoscopic image", sources=["upload"])
            button = gr.Button("Analyse", variant="primary")
            gr.Examples(
                examples=[str(HERE / "examples" / e["file"]) for e in EXAMPLES],
                example_labels=[e["caption"] for e in EXAMPLES],
                inputs=image,
                label="Examples (confirmed diagnosis and what the system did)",
            )
            gr.Markdown(EXAMPLES_NOTE)
        with gr.Column():
            decision = gr.Markdown()
            probabilities = gr.Label(num_top_classes=7, label="Probability of each diagnosis")
    gr.Markdown(
        "The 7 probabilities are shown for transparency. The plain diagnosis is unreliable "
        "(balanced accuracy 62% on held-out images): only the referral decision was validated."
    )
    button.click(analyse, inputs=image, outputs=[decision, probabilities])

if __name__ == "__main__":
    demo.launch()
