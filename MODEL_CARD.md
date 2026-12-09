# Model card: skin-lesion-triage (frozen system v1)

A model card says what a model is for, how it was evaluated and where it fails, so that
nobody uses it for something it was never shown to do. This one follows the structure of
[Mitchell et al., *Model Cards for Model Reporting* (2019)](https://arxiv.org/abs/1810.03993).

> **Not a medical device.** This is a research and portfolio project. It has not been
> clinically validated, it is not approved by any regulator, and it must not be used to make
> decisions about anyone's health.

## Model details

- **What it does.** Takes one **dermoscopic** image of a skin lesion and decides whether it
  should be **referred to a dermatologist**. It also gives probabilities for 7 diagnoses.
- **How it works.** Three frozen steps:
  1. **Embedding:** [DINOv2 ViT-B/14](https://huggingface.co/facebook/dinov2-base)
     (`facebook/dinov2-base`, general-purpose, trained by Meta on natural images, not on skin)
     turns the image, resized and cropped to 224×224, into a 768-number vector. DINOv2 is not
     fine-tuned.
  2. **Classifier:** standardisation + multinomial logistic regression (C = 0.01,
     balanced class weights) over the 7 HAM10000 classes.
  3. **Calibration and referral:** a prior shift to the HAM10000 training class counts,
     temperature scaling (T = 1.2424), and the rule
     **refer if P(melanoma) + P(basal cell carcinoma) + P(actinic keratosis / Bowen's) ≥ 0.0730**.
     The threshold was chosen on the training split to catch 95% of cancers.
- **Version.** Every setting is in [`configs/frozen_config.json`](configs/frozen_config.json),
  committed ([`974926b`](https://github.com/martinamorales/skin-lesion-triage/commit/974926bba222df6cf43089ab104d0d0bcdf38bd5), in [PR #9](https://github.com/martinamorales/skin-lesion-triage/pull/9/commits))
  before the test split was evaluated.
- **Author.** Martina Morales, 2026. **Code license:** MIT. **Model license:** see
  [Licenses](#licenses): the trained model inherits the **non-commercial** terms of its data.

## Intended use

- Showing, in a portfolio and for teaching, how a classifier can **decide which cases to refer**
  to a human: calibrated probabilities, a referral rule chosen for a target sensitivity, and a
  pre-registered evaluation on held-out and external data.
- Research on uncertainty, calibration and distribution shift in dermoscopy.

## Out of scope

- **Any clinical use**, including screening, diagnosis or reassuring a patient.
- **Self-diagnosis.** People checking their own moles with it, in any app or website. A
  "not referred" result does not mean a lesion is benign.
- **Commercial use**, which the training data license forbids. This includes mole-check
  campaigns run or sponsored by companies, such as skincare or dermatology brands.
- **Phone or clinical (non-dermoscopic) photos.** The model has only seen dermoscopy.
- **Other hospitals or devices without checking it there first.** On images from another
  hospital (BCN20000) it ended up referring most lesions, benign ones included (see below).
- **Darker skin tones.** Skin tone was never recorded in the data, and the system has not been
  evaluated across skin types.
- **Lesion types outside the 7 classes**, and any setting where melanoma metastases matter:
  they were the cancer type most often missed on BCN20000.

## Training data

**HAM10000** ([Tschandl et al., 2018](https://doi.org/10.1038/sdata.2018.161)): 10,015
dermoscopic images of 7,470 lesions from two sites, the ViDIR group of the Medical University
of Vienna (Austria) and a skin cancer practice in Queensland (Australia).

- **Labels:** 53% confirmed by histopathology, 37% by follow-up, 9% by expert consensus,
  under 1% by confocal microscopy.
- **Patients** (counted per image; the metadata has no patient identifier): median age 50
  (0–85); 54% male, 45% female, 1% unknown.
- **Skin tone:** not recorded. Given where the images come from, light skin types are most
  likely over-represented, but this cannot be checked.
- **Classes:** heavily imbalanced; nevi are 67% of the training images, dermatofibromas 1%.

Images were split **by lesion** (all photos of a lesion in the same split): training 7,018
images, validation 1,507, test 1,490 (1,121 lesions each for validation and test). Only the
training split was used to fit the frozen system.

## Evaluation

All intervals are 95%. Where two were computed (Wilson and lesion bootstrap), the more cautious
one is quoted. "Cancer" means melanoma, basal cell carcinoma and actinic keratosis / Bowen's
disease (plus, on BCN20000, squamous cell carcinoma and melanoma metastasis).

### HAM10000 test split (same sites, unseen lesions): evaluated once

| Metric | Result |
|---|---|
| **Cancers referred (sensitivity)** | **96.1%** (268 / 279; 93.1–97.8) |
| Melanomas referred | 94.3% (150 / 159; 89.6–97.0) |
| Images referred (workload) | 50.5% (43.2% of lesions) |
| Cancers among the images not referred | 1.5% (base rate 18.7%) |
| Plain 7-class diagnosis: balanced accuracy | 62.4% (55.9–69.4) |
| Plain diagnosis: melanoma recall | 54.1% (44.1–64.3) |
| Calibration error (ECE) | 2.1% |

Details: [notebook 06](notebooks/06_final_evaluation.ipynb).

### BCN20000 (another hospital): pre-registered external validation

17,790 dermoscopic images of 5,077 lesions from Hospital Clínic de Barcelona, 56% cancers.
Plan committed before any prediction:
[`configs/external_validation_plan.md`](configs/external_validation_plan.md).

| Metric | Result |
|---|---|
| **Cancers referred (sensitivity)** | **94.0%** (93.2–94.7), below the 95% target |
| Melanomas referred | 92.8% (91.4–94.1) |
| Squamous cell carcinoma referred (never seen in training) | 97.3% (95.6–98.4) |
| Melanoma metastases referred (never seen in training) | 81.8% (77.2–86.1) |
| Images referred (workload) | 83.7% (90.9% of lesions) |
| Cancers among the images not referred | 20.7% (base rate 56.0%) |
| Plain diagnosis, 7 known classes: balanced accuracy | 40.5% (38.2–43.1) |
| Calibration error (ECE) | 14.2% |

Details: [notebook 07](notebooks/07_external_validation.ipynb).

## Limitations and risks

- **It works worse in a hospital it was not trained on.** On images from Barcelona (other
  hospital, devices and patients) it still referred 94% of cancers, but it separated cancers
  from benign lesions much worse (AUC of P(cancer) 0.78 vs. 0.90) and
  referred most benign lesions too. The probabilities were also no longer calibrated (ECE
  14.2% vs. 2.1%). A new site needs its own labelled images to re-fit and re-check the system.
- **"Not referred" is not "benign".** On HAM10000 about 1 in 65 images that the rule clears is
  a cancer; on BCN20000, 1 in 5. The risk of false reassurance is the most serious one.
- **Melanoma is the weak point.** 9 of the 11 cancers missed on the HAM10000 test split were
  melanomas, and melanoma metastases were the type most often missed on BCN20000.
- **The plain diagnosis is unreliable.** Balanced accuracy is 62% on HAM10000 and 40% on
  BCN20000; the 7-class probabilities are shown for transparency, not as a diagnosis.
- **Skin tone was not evaluated.** No public dermoscopic dataset with skin-tone labels was
  found. Performance on darker skin is unknown and may be worse.
- **Image quality and artefacts** (hair, rulers, ink marks, blur) were not studied separately.
- **Small classes.** Dermatofibroma and vascular lesions have under 100 training images each.

## Room for improvement

This is version 1. The evaluation points to clear next steps:

- **Train on more than one hospital.** Fitting the classifier on images from several sites
  (e.g. HAM10000 together with part of BCN20000) should make it depend less on one site's
  devices and patients, and can be checked on a site left out.
- **Adapt the image model to dermoscopy.** DINOv2 was trained on everyday photos and is used
  as is; fine-tuning it, or comparing with encoders trained on skin images, may separate
  cancers from benign lesions better.
- **A local re-validation protocol.** A documented, pre-registered way for a new site to
  re-check the threshold and calibration on its own labelled images before using the system.
- **Skin tone.** Evaluate across skin types as soon as a suitable dermoscopic dataset with
  skin-tone labels is available.
- **Melanoma and its metastases**, the most often missed cancers: study which ones are missed
  and why.

## Licenses

| Component | License | Consequence |
|---|---|---|
| Code in this repository | MIT | Free to reuse |
| HAM10000 (training data) | CC BY-NC 4.0 | The trained model is shared for **non-commercial** use only, with attribution |
| BCN20000 (evaluation only) | CC BY-NC (ISIC Archive) | Images are not redistributed; they are downloaded on demand |
| DINOv2 weights | Apache 2.0 | Downloaded from Hugging Face at run time |

## Ethical considerations

- The images come from two centres in Austria and Australia; the people they represent are
  not the people a global tool would serve.
- A triage tool shifts work and risk: every "not referred" decision carries a small chance of a
  missed cancer, and every unnecessary referral costs a patient time and worry. Both rates are
  reported above, for both datasets, so that this trade-off is visible.
- Any public demo must show the "not a medical device" warning next to the result, not only
  in the documentation.
