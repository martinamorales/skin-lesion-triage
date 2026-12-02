# Demo example images

Six dermoscopic images from the **test split** of HAM10000, used as examples in the demo.
They were drawn at random (fixed seed) within six groups, by
[`scripts/pick_examples.py`](../scripts/pick_examples.py), so they show the system's mistakes
as well as its successes. [`examples.csv`](examples.csv) lists each image with its confirmed
diagnosis, how it was confirmed and the system's P(cancer).

| # | Image | Confirmed diagnosis | System decision |
|---|---|---|---|
| 1 | ISIC_0028777 | Melanoma (histopathology) | Referred (P(cancer) 38.8%) |
| 2 | ISIC_0028285 | Melanoma (histopathology) | **Missed**: not referred (5.0%) |
| 3 | ISIC_0027371 | Basal cell carcinoma (histopathology) | Referred (15.1%) |
| 4 | ISIC_0031927 | Actinic keratosis / Bowen's (histopathology) | Referred (37.0%) |
| 5 | ISIC_0026197 | Nevus (follow-up) | Not referred (2.9%) |
| 6 | ISIC_0026749 | Nevus (expert consensus) | Referred: false alarm (12.3%) |

## License and attribution

These images are part of the HAM10000 dataset, licensed
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). They are shared here
**for non-commercial use only**, unchanged, with attribution:

> Tschandl, P., Rosendahl, C. & Kittler, H. The HAM10000 dataset, a large collection of
> multi-source dermatoscopic images of common pigmented skin lesions.
> *Sci. Data* 5, 180161 (2018). https://doi.org/10.1038/sdata.2018.161
>
> Dataset: Harvard Dataverse, https://doi.org/10.7910/DVN/DBW86T
