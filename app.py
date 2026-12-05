"""Interactive demo: upload a dermoscopic image, see the triage decision.

    uv run --group embeddings --group demo python app.py

Then open http://127.0.0.1:7860. The first start downloads DINOv2 (~350 MB).
All the logic lives in the package (predict.py, demo_text.py); this file is only
the interface and its styles. Hugging Face Spaces runs this same file.
"""

from __future__ import annotations

import csv
from pathlib import Path

import gradio as gr

from skin_lesion_triage.demo_text import WARNING, decision_card, describe, probability_table
from skin_lesion_triage.predict import load_predictor

HERE = Path(__file__).resolve().parent
predictor = load_predictor(HERE / "models" / "triage_v1.json")  # loaded once, when the app starts

with open(HERE / "examples" / "examples.csv", encoding="utf-8") as f:
    EXAMPLES = list(csv.DictReader(f))
EXAMPLE_PATHS = [str(HERE / "examples" / e["file"]) for e in EXAMPLES]

EXAMPLES_NOTE = (
    "Six images from the HAM10000 test split, drawn at random within each group, mistakes "
    "included. HAM10000 (Tschandl et al., *Sci. Data* 2018, "
    "[doi:10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161)) is licensed "
    "[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): the images are shown for "
    "non-commercial use only, with attribution."
)

PLACEHOLDER = '<div class="placeholder">Pick an example or upload a dermoscopic image.</div>'

# Orange for "refer", neutral grey for "not referred": never green, which would read as
# "healthy". `.dark` is the class Gradio puts on the page in dark mode.
CSS = """
.warning { border: 1px solid #f4a261; background: #fff8f1; border-radius: 8px; padding: 2px 14px; }
.dark .warning { background: #2b2118; border-color: #9a5b2a; }
.decision { border-left: 6px solid; border-radius: 10px; padding: 14px 18px; }
.decision.refer { background: #fff1e6; border-color: #d9480f; color: #3b1d0a; }
.decision.clear { background: #f1f3f5; border-color: #6b7280; color: #1f2937; }
.dark .decision.refer { background: #3a2416; color: #ffe8d6; }
.dark .decision.clear { background: #2a2d33; color: #e5e7eb; }
.decision .headline { font-size: 1.5rem; font-weight: 700; margin-bottom: 4px; }
.decision .bar { position: relative; height: 12px; margin: 14px 0 4px;
                 background: rgba(127, 127, 127, 0.25); border-radius: 6px; }
.decision .fill { position: relative; height: 100%; border-radius: 6px; }
.decision.refer .fill { background: #d9480f; }
.decision.clear .fill { background: #6b7280; }
.decision .fill.overflow::after { content: ""; position: absolute; right: -9px; top: -3px;
                                  border: 9px solid transparent; border-right: 0; }
/* Only a referred lesion can pass the end of the axis (the threshold is far below it). */
.decision.refer .fill.overflow::after { border-left-color: #d9480f; }
.decision .threshold { position: absolute; top: -6px; width: 3px; height: 24px;
                       background: currentColor; border-radius: 2px; }
.decision .axis { display: flex; justify-content: space-between; font-size: 0.8rem; opacity: 0.7; }
.placeholder { padding: 40px 16px; text-align: center; opacity: 0.6;
               border: 1px dashed rgba(127, 127, 127, 0.5); border-radius: 10px; }
"""

THEME = gr.themes.Soft(primary_hue="orange", neutral_hue="slate")


def analyse(image):
    if image is None:
        return PLACEHOLDER, "", ""
    result = predictor(image)
    return decision_card(result), describe(result), probability_table(result)


def pick_example(event: gr.SelectData):
    """Load the clicked thumbnail into the image box (which then triggers the analysis)."""
    return EXAMPLE_PATHS[event.index]


with gr.Blocks(title="Skin lesion triage") as demo:
    gr.Markdown(
        "# Skin lesion triage\n"
        "Should a dermatologist see this lesion? The system refers it when its probability of "
        "cancer reaches a low threshold, chosen to miss as few cancers as possible."
    )
    gr.Markdown(WARNING, elem_classes="warning")
    with gr.Row(equal_height=False):
        with gr.Column():
            image = gr.Image(type="pil", label="Dermoscopic image", sources=["upload"], height=280)
            button = gr.Button("Analyse again", variant="secondary", size="sm")
            gallery = gr.Gallery(
                value=[(path, e["caption"]) for path, e in zip(EXAMPLE_PATHS, EXAMPLES)],
                label="Examples: click one (confirmed diagnosis and what the system did)",
                columns=3,
                height="auto",
                allow_preview=False,
                object_fit="cover",
            )
            gr.Markdown(EXAMPLES_NOTE)
        with gr.Column():
            decision = gr.HTML(PLACEHOLDER)
            explanation = gr.Markdown()
            # A plain table, not gr.Label: Label shows the top class as a big headline, which
            # reads as a diagnosis (e.g. "Benign keratosis" on a melanoma).
            probabilities = gr.Markdown()
    outputs = [decision, explanation, probabilities]
    gallery.select(pick_example, outputs=image)
    # `change` fires when an image is uploaded, an example is picked or the image is cleared,
    # so the result appears without an extra click; the button re-runs it.
    image.change(analyse, inputs=image, outputs=outputs)
    button.click(analyse, inputs=image, outputs=outputs)

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS)
