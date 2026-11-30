# External validation plan: BCN20000 (pre-registered)

Written and committed **before** any prediction was made on BCN20000. The analysis in
notebook 07 follows this plan; anything not listed here is reported as exploratory.

## System under test

Exactly the system evaluated on the HAM10000 test split, unchanged:
[`frozen_config.json`](frozen_config.json). DINOv2 embeddings, logistic regression
(C = 0.01) trained on the HAM10000 training split, prior shift with the HAM10000
training class counts, temperature T = 1.2424, and the referral rule
*refer if P(mel) + P(bcc) + P(akiec) ≥ 0.07299*.

No setting is refit, re-tuned or re-chosen on BCN20000. Whatever the results, the
frozen system is not changed because of them.

## Data

All 17,790 BCN20000 images with a diagnosis (ISIC Archive collection 249, 5,077
lesions), labelled with `skin_lesion_triage.isic.map_bcn_diagnosis`. Embeddings are
computed with the same DINOv2 encoder as HAM10000 (checked: identical vectors on CPU
and GPU).

Cancers are `mel`, `bcc`, `akiec`, plus two types absent from HAM10000:
squamous cell carcinoma (`scc`) and melanoma metastasis (`mel_metastasis`).
`scar` is benign and also unseen.

## Primary outcome

**Sensitivity of the referral rule for all cancers** (share of cancer images referred),
with a 95% Wilson interval and a 95% lesion-level bootstrap interval; the more cautious
of the two is quoted (rule adopted in notebook 06).

## Secondary outcomes

1. Sensitivity for each cancer type: `mel`, `bcc`, `akiec`, `scc`, `mel_metastasis`.
2. Share of lesions referred, and share of cancers among the cleared lesions.
3. On the images of the 7 classes the model knows: balanced accuracy, macro-F1,
   melanoma recall (classifier's own predictions), ECE of the calibrated probabilities
   and AURC.
4. **Prevalence analysis.** BCN20000 has far more cancers than HAM10000 (56% vs. 19%),
   while the prior shift assumes HAM10000 proportions. As a pre-specified sensitivity
   analysis, the primary outcome is also computed with the prior shift set to the
   BCN20000 class proportions of the 7 known classes. This uses BCN labels, so it is
   **not** a deployable result: it measures how much of any drop is due to prevalence.

## Expectations (stated before looking)

- Sensitivity below the 95% reached on HAM10000, because of the change of hospital,
  devices and population, and because the HAM10000 prior pushes cancer probabilities
  down in a population with three times more cancers.
- A higher share of lesions referred than on HAM10000 (more cancers to refer).
- Squamous cell carcinoma probably caught often, since it resembles actinic keratosis /
  Bowen's disease; melanoma metastases are hard to predict.
- The plain 7-class diagnosis lower than on the HAM10000 test split (62.4% balanced
  accuracy).
