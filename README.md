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
- [ ] Evaluation under distribution shift and across skin-tone subgroups
- [ ] Interactive demo and model card

## Getting started

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/martinamorales/skin-lesion-triage.git
cd skin-lesion-triage
uv sync          # create the virtual environment and install dependencies
uv run pytest    # run the test suite
```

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
