# Phase 5 - Local web application

A Streamlit application that runs on the local computer and classifies uploaded photographs of Adidas or Jockey socks as
**Real** or **Fake**. It uses exactly the same pre-processing, multi-scale crops, DINOv2 encoders and classifiers as the
experiments, so its verdicts match the results of phases 3 and 4.

![Main screen](screenshot.jpg)

## Run

From the repository root:

```powershell
streamlit run phase5_web_app/app.py
```

Then open http://localhost:8501.

1. Choose the product (Adidas or Jockey) and the zoom level at which the photographs were taken (Adidas 2x, 5x or 10x;
   Jockey 3x, 6x or 10x). Adidas photographs taken at 10x are analysed with the 5x Adidas classifier.
2. Upload one or more photographs (or use the **Try sample photos** tab, which runs on the photographs in `data/samples/`).
3. Each photograph gets a Real / Fake verdict and the probability of fake. The model card in the side panel lists the
   measured accuracy for real and fake products at each zoom level.

## Automatic calibration

The user is never asked which phone took the photograph:

| Situation | Statistics used for feature standardisation |
|---|---|
| Photograph from one of the two phones used in the project (read from EXIF) | stored statistics of that phone and zoom level |
| Eight or more photographs from another phone uploaded together | statistics of the uploaded batch |
| Fewer photographs from another phone | average statistics of the two project phones |

## Model files

* `models/deploy/<product>_dinov2_{b,l}.npz` (included, < 1 MB): classifier weights and standardisation statistics.
* DINOv2-B and DINOv2-L weights are downloaded automatically by `timm` from the Hugging Face hub on first use and cached.
