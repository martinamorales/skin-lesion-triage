"""Assemble the Hugging Face Space for the demo in space/ (git-ignored).

    uv run python scripts/build_space.py

A Space is its own git repository with its own layout: app.py and demo.css at the root, the
package next to it, a requirements.txt, and a README.md whose header configures
the Space. This script builds that folder from this repository, so there is a
single source of truth; library versions are copied from uv.lock, so the Space
runs the versions the demo was tested with.
"""

from __future__ import annotations

import shutil
import tomllib
from pathlib import Path

OUT = Path("space")
PACKAGES = ["torch", "transformers", "numpy", "scipy", "pandas", "scikit-learn", "pillow"]
PYTHON_VERSION = "3.12"
GITHUB = "https://github.com/martinamorales/skin-lesion-triage"


def locked_versions() -> dict[str, str]:
    lock = tomllib.loads(Path("uv.lock").read_text(encoding="utf-8"))
    return {p["name"]: p["version"] for p in lock["package"] if "version" in p}


def main() -> None:
    versions = locked_versions()
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()

    for name in ["app.py", "demo.css"]:
        shutil.copyfile(name, OUT / name)
    shutil.copytree("src/skin_lesion_triage", OUT / "skin_lesion_triage",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (OUT / "models").mkdir()
    shutil.copyfile("models/triage_v1.json", OUT / "models" / "triage_v1.json")
    shutil.copytree("examples", OUT / "examples")

    # The CPU build of PyTorch: Spaces on free hardware have no GPU, and it is ~10x smaller.
    requirements = ["--extra-index-url https://download.pytorch.org/whl/cpu"]
    requirements += [f"{p}=={versions[p]}" for p in PACKAGES]
    (OUT / "requirements.txt").write_text("\n".join(requirements) + "\n", encoding="utf-8")

    (OUT / "README.md").write_text(f"""---
title: Skin Lesion Triage
emoji: 🔬
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: {versions["gradio"]}
python_version: "{PYTHON_VERSION}"
app_file: app.py
pinned: false
license: cc-by-nc-4.0
short_description: Research demo of an uncertainty-aware dermoscopy triage
---

# Skin lesion triage (research demo)

**Not a medical device.** Upload a dermoscopic image to see whether the frozen triage system
would refer the lesion to a dermatologist, with its probability of cancer and the
probabilities of 7 diagnoses.

Code, evaluation and limitations: [{GITHUB}]({GITHUB}) and its
[model card]({GITHUB}/blob/main/MODEL_CARD.md).

The code is MIT-licensed. This Space holds the trained model and six HAM10000 example images,
which follow the HAM10000 license, CC BY-NC 4.0: **non-commercial use only**, with attribution
(Tschandl et al., *Sci. Data* 2018, doi:10.1038/sdata.2018.161).
""", encoding="utf-8")

    files = sorted(p.relative_to(OUT).as_posix() for p in OUT.rglob("*") if p.is_file())
    print(f"Built {OUT}/ with {len(files)} files:")
    print("\n".join(f"  {f}" for f in files))
    print("\nrequirements.txt:\n" + (OUT / "requirements.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
