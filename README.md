# Skin Lesion Triage

> An uncertainty-aware skin lesion classifier that knows when to defer to a dermatologist.

[![CI](https://github.com/martinamorales/skin-lesion-triage/actions/workflows/ci.yml/badge.svg)](https://github.com/martinamorales/skin-lesion-triage/actions/workflows/ci.yml)

**Status:** 🚧 Work in progress

## Motivation

Most skin lesion classifiers report a single accuracy number. In a clinical setting, a
model that is confidently wrong is dangerous. This project explores a more realistic
workflow: the model handles the cases it is confident about and **refers uncertain
cases to a human expert**.

## Planned features

- [x] Patient/lesion-level data splits (no data leakage)
- [x] Baseline classifier on top of pretrained foundation-model embeddings
- [x] Probability calibration (reliability diagrams, temperature scaling, prior shift)
- [x] Selective prediction: risk–coverage curves and a "defer" option
- [x] Pre-registered final evaluation on a held-out test split, with lesion-level confidence intervals
- [x] Pre-registered external validation in another hospital (BCN20000)
- [ ] Evaluation across skin-tone subgroups (no public dermoscopic dataset with skin-tone labels found yet)
- [x] [Model card](MODEL_CARD.md): intended use, evaluation on both datasets, limitations, licenses
- [x] Interactive demo (Gradio, runs locally; see below)

## Results (held-out test split)

Evaluated **once**, with every setting frozen beforehand in
[`configs/frozen_config.json`](configs/frozen_config.json) (committed before the test split was
looked at). Test: 1,490 dermoscopic images from 1,121 lesions of HAM10000.

| | Test | Validation |
|---|---|---|
| **Cancers referred to a dermatologist** (melanoma, BCC, AKIEC) | **96.1%** (268 / 279; 95% CI 93.1–97.8) | 96.9% |
| Melanomas referred | 94.3% (150 / 159; 95% CI 89.6–97.0) | 95.8% |
| Images referred (dermatologist workload) | 50.5% (43.2% of lesions) | 52.3% |
| Cancers among the images cleared by the model | 1.5% (base rate 18.7%) | 1.3% |
| Plain 7-class diagnosis: balanced accuracy | 62.4% | 71.1% |

The referral rule transferred almost unchanged to unseen lesions; the plain diagnosis did not.
The main limitation is melanoma: 9 of the 11 missed cancers were melanomas. All images come
from the same two sites as the training data. Details in
[notebook 06](notebooks/06_final_evaluation.ipynb).

## External validation (another hospital)

The same frozen system, unchanged, on **BCN20000** (Hospital Clínic de Barcelona): 17,790
dermoscopic images from 5,077 lesions, with 56% cancers and two cancer types the model never
saw. The analysis was pre-registered in
[`configs/external_validation_plan.md`](configs/external_validation_plan.md) before any
prediction was made.

| | BCN20000 | HAM10000 test |
|---|---|---|
| **Cancers referred** | **94.0%** (9,358 / 9,959; 95% CI 93.2–94.7) | 96.1% |
| Melanomas referred | 92.8% (91.4–94.1) | 94.3% |
| Melanoma metastases referred (never seen) | 81.8% (77.2–86.1) | — |
| Images referred (workload) | 83.7% (90.9% of lesions) | 50.5% (43.2% of lesions) |
| Cancers among the images cleared | 20.7% (base rate 56.0%) | 1.5% (base rate 18.7%) |
| AUC of P(cancer), exploratory | 0.78 | 0.90 |

Sensitivity dropped only slightly, though below the 95% target, but the triage lost its purpose: it refers most of the
benign lesions too, because the model separates cancers from benign lesions worse in the new
hospital. Using it at another site would need that site's own labelled images to re-fit and
re-check it first. Details in [notebook 07](notebooks/07_external_validation.ipynb).

## Getting started

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/martinamorales/skin-lesion-triage.git
cd skin-lesion-triage
uv sync          # create the virtual environment and install dependencies
uv run pytest    # run the test suite
```

## Interactive demo

![Demo: a referred melanoma, then a melanoma the system misses](docs/demo.gif)

Pick one of the six example images (from the test split, mistakes included) or upload a
dermoscopic image: the app shows the referral decision, the probability of cancer against the
threshold and the 7 diagnosis probabilities, next to the limits from the
[model card](MODEL_CARD.md). It runs locally:

```bash
uv run --group embeddings --group demo python app.py   # then open http://127.0.0.1:7860
```

The demo uses the frozen system exported to [`models/triage_v1.json`](models/triage_v1.json)
(plain numbers, no pickle) and DINOv2 pinned to the exact version the embeddings were computed
with. The first start downloads DINOv2 (~350 MB).

There is no hosted version for now (Gradio apps on Hugging Face Spaces need a paid plan);
[`scripts/build_space.py`](scripts/build_space.py) assembles a ready-to-upload Space.

## Notebooks

The analysis is documented step by step in Jupyter notebooks. Each one can be opened
directly in Google Colab, where it downloads the data and installs the project itself.

| Notebook | Description | |
|---|---|---|
| [01 · Data exploration](notebooks/01_data_exploration.ipynb) | Class imbalance, label quality, images per lesion (data leakage), patient demographics | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/martinamorales/skin-lesion-triage/blob/main/notebooks/01_data_exploration.ipynb) |
| [02 · Embeddings](notebooks/02_embeddings.ipynb) | Turn every image into a vector with two frozen foundation models (DINOv2, BiomedCLIP); needs a GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/martinamorales/skin-lesion-triage/blob/main/notebooks/02_embeddings.ipynb) |
| [03 · Baseline classifier](notebooks/03_baseline.ipynb) | Logistic regression on the embeddings: regularisation chosen on validation, balanced accuracy, per-class recall, confusion matrices | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/martinamorales/skin-lesion-triage/blob/main/notebooks/03_baseline.ipynb) |
| [04 · Calibration](notebooks/04_calibration.ipynb) | Is the model's confidence trustworthy? Reliability diagrams, ECE, temperature scaling, and a prior shift that makes the melanoma probability honest | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/martinamorales/skin-lesion-triage/blob/main/notebooks/04_calibration.ipynb) |
| [05 · Knowing when to defer](notebooks/05_selective_prediction.ipynb) | Risk-coverage curves, and a referral rule on the probability of cancer that catches 95% of cancers while clearing about half of the lesions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/martinamorales/skin-lesion-triage/blob/main/notebooks/05_selective_prediction.ipynb) |
| [06 · Final evaluation](notebooks/06_final_evaluation.ipynb) | The frozen system evaluated once on the untouched test split: validation vs. test with lesion-level bootstrap intervals, cancers caught and missed by type | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/martinamorales/skin-lesion-triage/blob/main/notebooks/06_final_evaluation.ipynb) |
| [07 · External validation](notebooks/07_external_validation.ipynb) | The frozen system in another hospital (BCN20000): pre-registered outcomes, unseen cancer types, prevalence analysis, and why the referral workload rises | local only (needs the BCN20000 images and embeddings) |

To run them locally instead: `uv sync --group notebooks`, then open the notebook in
VS Code or Jupyter.

## Data

Datasets are **not** included in this repository. See [`data/README.md`](data/README.md)
for download instructions.

## Disclaimer

This is a research and educational project. It is **not** a medical device and must not
be used for clinical diagnosis.

## License

[MIT](LICENSE)
