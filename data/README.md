# Data

This folder is ignored by Git (except this file). Datasets are downloaded on demand
and are **never** committed to the repository.

## HAM10000

10,015 dermatoscopic images of pigmented skin lesions across 7 diagnostic categories,
with metadata (lesion id, diagnosis, diagnosis method, age, sex, body location).

Download it from the repository root with:

```bash
uv run python -m skin_lesion_triage.download
```

This fetches ~2.8 GB from [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T),
verifies the MD5 checksum of every file and produces:

```
data/ham10000/
├── HAM10000_metadata.csv
├── HAM10000_images_part_1.zip
├── HAM10000_images_part_2.zip
└── images/              # 10,015 .jpg files
```

Re-running the command is safe: files that are already present and valid are skipped.

**License:** [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
(non-commercial use only, with attribution). The repository does not ship the dataset,
except six test images used as demo examples ([`examples/`](../examples/README.md)).

**Citation:**

> Tschandl, P., Rosendahl, C. & Kittler, H. The HAM10000 dataset, a large collection
> of multi-source dermatoscopic images of common pigmented skin lesions.
> *Sci. Data* 5, 180161 (2018). https://doi.org/10.1038/sdata.2018.161

## BCN20000 (external validation)

Dermoscopic images from the Hospital Clínic de Barcelona (2010–2016), used only to
check whether the frozen triage rule works on another hospital's images. It is never
used for training or for choosing any setting.

Download it from the repository root with:

```bash
uv run python -m skin_lesion_triage.isic
```

This reads the metadata of [ISIC Archive collection 249](https://api.isic-archive.com/collections/249/)
through the public ISIC API, keeps the 17,790 images that have a diagnosis (the rest
belong to a private challenge test set), downloads them (~1.1 GB, size-checked) and
produces:

```
data/bcn20000/
├── metadata.csv         # ISIC metadata + our label in the `dx` column
└── images/              # 17,790 .jpg files
```

Diagnoses are mapped to the HAM10000 classes, plus three types the model never saw:
squamous cell carcinoma (`scc`), melanoma metastasis (`mel_metastasis`) and scar (`scar`).

**License:** CC BY-NC, as listed in the ISIC Archive (non-commercial use; the images are
not redistributed).

**Citation:**

> Hernández-Pérez, C. et al. BCN20000: Dermoscopic lesions in the wild.
> *Sci. Data* 11, 641 (2024). https://doi.org/10.1038/s41597-024-03387-w
