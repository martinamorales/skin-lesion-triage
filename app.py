"""Interactive demo: choose a dermoscopic image, see the triage decision.

    uv run --group embeddings --group demo python app.py

Then open http://127.0.0.1:7860. The first start downloads DINOv2 (~350 MB).
The logic lives in the package (predict.py, demo_text.py) and the styles in
demo.css; this file only connects them. Hugging Face Spaces runs this same file.
"""

from __future__ import annotations

import base64
import csv
import io
from functools import cache, partial
from pathlib import Path

import gradio as gr
from PIL import Image, ImageOps

from skin_lesion_triage.demo_text import WARNING, example_labels, result_card
from skin_lesion_triage.predict import load_predictor

HERE = Path(__file__).resolve().parent
predictor = load_predictor(HERE / "models" / "triage_v1.json")  # loaded once, when the app starts

with open(HERE / "examples" / "examples.csv", encoding="utf-8") as f:
    EXAMPLES = list(csv.DictReader(f))
EXAMPLE_PATHS = [HERE / "examples" / e["file"] for e in EXAMPLES]

RAYS = "".join(
    f'<rect x="96" y="4" width="8" height="26" rx="4" transform="rotate({angle} 100 100)"/>'
    for angle in range(0, 360, 20)
)
HEADER = f"""
<header class="hero">
  <svg class="sun" viewBox="0 0 200 200" aria-hidden="true"><circle cx="100" cy="100" r="58"/>{RAYS}</svg>
  <h1>Skin lesion triage</h1>
  <p>Should a dermatologist see this lesion?</p>
</header>
<div class="notice">{WARNING}</div>
"""

PLACEHOLDER = '<div class="placeholder">Choose an image above to see the decision here.</div>'

FOOTER = """
<section class="care">
  <h2>Care for your skin in the sun</h2>
  <ul>
    <li><b>Check the UV index</b>Protect your skin when it is 3 or higher.</li>
    <li><b>Cover up and find shade</b>Clothing, a wide-brimmed hat and sunglasses, especially around midday.</li>
    <li><b>Noticed a changing mole or a new mark that stays?</b>See a health professional, whatever this demo says.</li>
  </ul>
  <p>General information, not used by the model. Sources:
    <a href="https://www.who.int/news-room/questions-and-answers/item/radiation-protecting-against-skin-cancer"
       target="_blank" rel="noopener">WHO</a> (sun protection),
    <a href="https://www.nhs.uk/conditions/moles/" target="_blank" rel="noopener">NHS</a> (moles).</p>
</section>
<p class="credits">Examples: six images from the HAM10000 test split, drawn at random within each group,
  mistakes included. HAM10000 (Tschandl et al., <i>Sci. Data</i> 2018,
  <a href="https://doi.org/10.1038/sdata.2018.161" target="_blank" rel="noopener">doi:10.1038/sdata.2018.161</a>)
  is licensed <a href="https://creativecommons.org/licenses/by-nc/4.0/" target="_blank" rel="noopener">CC BY-NC 4.0</a>:
  shown for non-commercial use only, with attribution.</p>
"""

HEAD = (
    '<link rel="stylesheet" '
    'href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;800&display=swap">'
)
# The design has a single, light palette: ignore the browser's dark mode.
LIGHT_ONLY = "() => document.body.classList.remove('dark')"


def step(number: int, title: str) -> str:
    return f'<h2 class="step"><span>{number}</span>{title}</h2>'


def photo_uri(image: Image.Image, size: int = 800) -> str:
    """The image as a small JPEG inside the page itself (only for display, not for the model)."""
    small = image.convert("RGB")
    small.thumbnail((size, size))
    buffer = io.BytesIO()
    small.save(buffer, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


@cache  # six fixed images: each one is analysed once, then shown instantly
def analyse_example(index: int) -> str:
    with Image.open(EXAMPLE_PATHS[index]) as image:
        return result_card(predictor(image), photo_uri(image), EXAMPLES[index]["diagnosis"])


def analyse_upload(path: str) -> str:
    try:
        with Image.open(path) as file:
            image = ImageOps.exif_transpose(file).convert("RGB")
    except (OSError, Image.DecompressionBombError) as error:
        raise gr.Error("This file could not be read as an image. Try a JPG or PNG.") from error
    return result_card(predictor(image), photo_uri(image))


def highlight(selected: int | None) -> list:
    """Mark the chosen example (none for an uploaded image)."""
    return [gr.update(variant="primary" if k == selected else "secondary") for k in range(len(EXAMPLES))]


with gr.Blocks(title="Skin lesion triage") as demo:
    gr.HTML(HEADER)
    with gr.Column(elem_classes="page"):
        gr.HTML(step(1, "Choose an example or upload an image"))
        with gr.Row(elem_classes="picker"):
            tiles = [
                gr.Button(label, icon=path, elem_classes="tile", min_width=0)
                for label, path in zip(example_labels([e["diagnosis"] for e in EXAMPLES]), EXAMPLE_PATHS)
            ]
            upload = gr.UploadButton(
                "Upload image", file_types=["image"], elem_classes=["tile", "upload"], min_width=0
            )
        gr.HTML(step(2, "See the decision"))
        result = gr.HTML(PLACEHOLDER, elem_id="result")
        gr.HTML(FOOTER)

    # One analysis at a time, shared by all the buttons: results arrive in the order of the
    # clicks, so the last image chosen is always the one that stays on screen.
    one_at_a_time = {"concurrency_limit": 1, "concurrency_id": "model"}
    for k, tile in enumerate(tiles):
        tile.click(partial(highlight, k), outputs=tiles, queue=False, show_progress="hidden")
        tile.click(partial(analyse_example, k), outputs=result, api_name=f"example_{k + 1}", **one_at_a_time)
    upload.upload(partial(highlight, None), outputs=tiles, queue=False, show_progress="hidden")
    upload.upload(analyse_upload, inputs=upload, outputs=result, api_name="analyse", **one_at_a_time)

if __name__ == "__main__":
    demo.launch(css_paths=HERE / "demo.css", head=HEAD, js=LIGHT_ONLY)
