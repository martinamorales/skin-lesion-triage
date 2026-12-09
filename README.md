# Skin Lesion Triage

> A dermoscopy triage system that decides which skin lesions a dermatologist should see,
> evaluated like a clinical study: pre-registered, on held-out lesions and in another hospital.

[![CI](https://github.com/martinamorales/skin-lesion-triage/actions/workflows/ci.yml/badge.svg)](https://github.com/martinamorales/skin-lesion-triage/actions/workflows/ci.yml)
![Python 3.12 | 3.14](https://img.shields.io/badge/python-3.12%20%7C%203.14-blue)
![Tests: 187](https://img.shields.io/badge/tests-187-brightgreen)
[![Model card](https://img.shields.io/badge/model%20card-read-orange)](MODEL_CARD.md)
![License: code MIT, model CC BY-NC](https://img.shields.io/badge/license-code%20MIT%20%7C%20model%20CC%20BY--NC-lightgrey)

> **Not a medical device.** A research and portfolio project, not clinically validated.

![Demo: a melanoma the system refers, then a melanoma it misses](docs/demo.gif)

## At a glance

- **The task.** Not "diagnose the lesion", but "should a dermatologist see it?": a referral
  rule tuned to catch 95% of cancers (melanoma, basal cell carcinoma, actinic keratosis / Bowen's).
- **On unseen lesions** (HAM10000 test split, evaluated once): **96.1% of cancers referred**
  (95% CI 93.1–97.8) while referring about half of the images.
- **In another hospital** (BCN20000, Barcelona, 17,790 images): **94.0% of cancers referred**,
  but it referred **84% of all images**: the model separates cancers from benign lesions worse
  there (AUC 0.90 → 0.78). Reported as the main limitation, not hidden.
- **Engineering.** Every setting frozen and committed before each evaluation, 187 tests with
  CI, a [model card](MODEL_CARD.md), and a local demo built on a portable, pickle-free model.

## How it works

```mermaid
flowchart LR
    A["Dermoscopic image"] --> B["DINOv2 (frozen)<br/>768 numbers"]
    B --> C["Logistic regression<br/>7 diagnoses"]
    C --> D["Calibration<br/>prior shift + temperature"]
    D --> E{"P(cancer) ≥ 7.3% ?"}
    E -->|yes| F["Refer to a dermatologist"]
    E -->|no| G["Not referred<br/>(not the same as benign)"]
```

1. **DINOv2**, a general-purpose vision model by Meta, turns each image into 768 numbers. It
   is used as is: no fine-tuning, so everything else runs on a laptop CPU.
2. A **logistic regression** trained on 7,018 HAM10000 images gives a probability for each of
   7 diagnoses.
3. **Calibration** makes those probabilities honest: a 30% means about 30%.
4. The **referral rule** adds the three cancer probabilities and refers the lesion at 7.3% or
   above, a threshold chosen on the training data to catch 95% of cancers.

## Key design decisions

| Decision | Why |
|---|---|
| Split the data **by lesion**, not by image | Many lesions have several photos; a split by image would leak near-duplicates into the test set |
| **Frozen foundation model** + a simple classifier | Strong features with little data and no GPU; DINOv2 beat BiomedCLIP on validation (balanced accuracy 71% vs. 66%) |
| **Calibrate** before deciding | Balanced class weights inflated the melanoma probability (18.5% on average for an 11% class); a threshold needs honest probabilities |
| **Triage, not diagnosis** | The 7-class diagnosis is unreliable (62% balanced accuracy on test); a low referral threshold is far more robust |
| **Pre-registration** | Settings ([`frozen_config.json`](configs/frozen_config.json)) and the external validation plan were committed before the test split and BCN20000 were evaluated. Pull requests are squashed into `main`, so the order is visible in their original commits: [`974926b`](https://github.com/martinamorales/skin-lesion-triage/commit/974926bba222df6cf43089ab104d0d0bcdf38bd5) in [PR #9](https://github.com/martinamorales/skin-lesion-triage/pull/9/commits) and [`61792e6`](https://github.com/martinamorales/skin-lesion-triage/commit/61792e6d99a214c243cf41fab9cb93f101ec5f1e) in [PR #10](https://github.com/martinamorales/skin-lesion-triage/pull/10/commits) |
| **Portable model, no pickle** | The demo loads [`triage_v1.json`](models/triage_v1.json) (146 KB of plain numbers) with numpy only; it reproduces the frozen system's decisions exactly |

## Results

### Unseen lesions: HAM10000 test split

Evaluated **once**: 1,490 dermoscopic images from 1,121 lesions, never used for any choice.

| | Test | Validation |
|---|---|---|
| **Cancers referred to a dermatologist** | **96.1%** (268 / 279; 95% CI 93.1–97.8) | 96.9% |
| Melanomas referred | 94.3% (150 / 159; 95% CI 89.6–97.0) | 95.8% |
| Images referred (dermatologist workload) | 50.5% (43.2% of lesions) | 52.3% |
| Cancers among the images not referred | 1.5% (base rate 18.7%) | 1.3% |
| Plain 7-class diagnosis: balanced accuracy | 62.4% | 71.1% |

The referral rule held up on unseen lesions; the plain diagnosis did not. 9 of the 11 missed
cancers were melanomas. Details: [notebook 06](notebooks/06_final_evaluation.ipynb).

### Another hospital: BCN20000 (pre-registered external validation)

The same frozen system, unchanged, on 17,790 dermoscopic images from 5,077 lesions of Hospital
Clínic de Barcelona: 56% cancers, including two types the model never saw. Plan committed before
any prediction: [`external_validation_plan.md`](configs/external_validation_plan.md).

| | BCN20000 | HAM10000 test |
|---|---|---|
| **Cancers referred** | **94.0%** (9,358 / 9,959; 95% CI 93.2–94.7) | 96.1% |
| Melanomas referred | 92.8% (91.4–94.1) | 94.3% |
| Melanoma metastases referred (never seen) | 81.8% (77.2–86.1) | — |
| Images referred (workload) | 83.7% (90.9% of lesions) | 50.5% (43.2% of lesions) |
| Cancers among the images not referred | 20.7% (base rate 56.0%) | 1.5% (base rate 18.7%) |
| AUC of P(cancer), exploratory | 0.78 | 0.90 |

Sensitivity dropped only slightly, though below the 95% target, but the triage lost its purpose:
it refers most benign lesions too. Using it at another site would need that site's own labelled
images to re-fit and re-check it first. Details: [notebook 07](notebooks/07_external_validation.ipynb).

## Try it

The demo runs on your own computer; there is no hosted version. Requires
[uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/martinamorales/skin-lesion-triage.git
cd skin-lesion-triage
uv sync                                                # environment and dependencies
uv run pytest                                          # run the tests
uv run --group embeddings --group demo python app.py   # start the demo on your computer
```

Once it prints `Running on local URL`, open http://127.0.0.1:7860 in your browser. The first
start downloads DINOv2 (~350 MB), and starting can take several minutes on a computer with
little memory.

The demo offers six example images from the test split, drawn at random within six groups,
mistakes included ([`examples/`](examples/README.md)), or you can upload your own dermoscopic
image. To host it, [`build_space.py`](scripts/build_space.py) assembles a ready-to-upload
Hugging Face Space (Gradio apps there need a paid plan).

## Notebooks

The analysis, step by step. Notebooks 01–06 open directly in Google Colab, where they download
the data and install the project themselves.

| Notebook | What it answers | |
|---|---|---|
| [01 · Data exploration](notebooks/01_data_exploration.ipynb) | Class imbalance, label quality, images per lesion (data leakage), patients | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/martinamorales/skin-lesion-triage/blob/main/notebooks/01_data_exploration.ipynb) |
| [02 · Embeddings](notebooks/02_embeddings.ipynb) | Every image as a vector, with two frozen foundation models (DINOv2, BiomedCLIP); needs a GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/martinamorales/skin-lesion-triage/blob/main/notebooks/02_embeddings.ipynb) |
| [03 · Baseline classifier](notebooks/03_baseline.ipynb) | Logistic regression: regularisation chosen on validation, per-class recall, confusion matrices | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/martinamorales/skin-lesion-triage/blob/main/notebooks/03_baseline.ipynb) |
| [04 · Calibration](notebooks/04_calibration.ipynb) | Is the model's confidence trustworthy? Reliability diagrams, ECE, temperature scaling, prior shift | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/martinamorales/skin-lesion-triage/blob/main/notebooks/04_calibration.ipynb) |
| [05 · Knowing when to defer](notebooks/05_selective_prediction.ipynb) | Risk–coverage curves, and a referral rule that catches 95% of cancers while clearing about half of the images | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/martinamorales/skin-lesion-triage/blob/main/notebooks/05_selective_prediction.ipynb) |
| [06 · Final evaluation](notebooks/06_final_evaluation.ipynb) | The frozen system, once, on the untouched test split, with lesion-level bootstrap intervals | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/martinamorales/skin-lesion-triage/blob/main/notebooks/06_final_evaluation.ipynb) |
| [07 · External validation](notebooks/07_external_validation.ipynb) | The frozen system in another hospital: unseen cancer types, prevalence analysis, why the workload rises | local only (needs the BCN20000 images and embeddings) |

To run them locally: `uv sync --group notebooks`, then open them in VS Code or Jupyter.

## Repository structure

```
src/skin_lesion_triage/   the package
  download.py, isic.py      reproducible downloads (HAM10000, BCN20000 from the ISIC Archive)
  splits.py                 train / validation / test split by lesion
  encoders.py, embeddings.py  frozen DINOv2 and BiomedCLIP encoders (DINOv2 pinned to one version)
  baseline.py               logistic regression on the embeddings
  calibration.py            temperature scaling, prior shift, reliability curves, ECE
  selective.py, bootstrap.py  referral rule, risk–coverage, Wilson and lesion-bootstrap intervals
  frozen.py, portable.py    the frozen system, and its pickle-free JSON export
  predict.py, demo_text.py  image -> decision pipeline and the demo's wording
configs/                  frozen settings and the pre-registered external validation plan
scripts/                  freeze, export, embed BCN20000, check the demo pipeline, build the Space
notebooks/                the analysis (01–07)
models/triage_v1.json     the exported system used by the demo
examples/                 six test images for the demo, with attribution
tests/                    187 tests; CI runs 185 on every pull request (2 need PyTorch)
app.py, demo.css          the Gradio demo and its styles
```

## Data and licenses

| Component | License |
|---|---|
| Code in this repository | [MIT](LICENSE) |
| Trained model ([`models/`](models/)) and example images ([`examples/`](examples/)) | **Non-commercial use only**, with attribution, as required by the HAM10000 license (CC BY-NC 4.0) |
| HAM10000 (training and test data) | CC BY-NC 4.0; downloaded on demand, see [`data/README.md`](data/README.md) |
| BCN20000 (external validation) | CC BY-NC (ISIC Archive); downloaded on demand, not redistributed |

Datasets: Tschandl, Rosendahl & Kittler, *The HAM10000 dataset*, Sci. Data 5, 180161 (2018),
[doi:10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161); Hernández-Pérez et al.,
*BCN20000: Dermoscopic lesions in the wild*, Sci. Data 11, 641 (2024),
[doi:10.1038/s41597-024-03387-w](https://doi.org/10.1038/s41597-024-03387-w), via the
[ISIC Archive](https://www.isic-archive.com).

## Disclaimer

This is a research and educational project. It is **not** a medical device and must not be used
for clinical diagnosis, screening or self-diagnosis. See the [model card](MODEL_CARD.md) for its
intended use and limitations.
