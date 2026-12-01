# Phase 3 - Real vs fake Adidas

Real and counterfeit Adidas socks photographed by both authors with their own phones at **2x**, **5x** and **10x** zoom
(1,437 distinct photographs: 416 at 2x and 5x, and 507 real and 514 fake at 10x; see [`../data/README.md`](../data/README.md)). The code is the shared multi-scale pipeline in
[`../src/fakeprod/`](../src/fakeprod/); Phase 4 (Jockey) uses exactly the same code and settings.

## Method in short

1. Orientation fix, resize to 2048 px, grayscale normalisation (grey-world white balance + luminance standardisation).
2. 23 square crops at four scales: 1 global, 6 mid (1/2), 8 fine (1/4), 8 micro (1/8 of the shorter side).
3. Frozen DINOv2-B and DINOv2-L embeddings of every crop; global embedding joined with the mean of the local crops.
4. Feature standardisation per camera and zoom level.
5. Class-balanced ridge classifier (C = 1) per encoder; the two probabilities of fake are averaged; fake if >= 0.5.

## Run

From the repository root (the datasets must be in `data/raw/`):

```powershell
python -m src.fakeprod.inventory          # inventory, EXIF and image statistics -> data/manifest_fakeprod.csv
python -m src.fakeprod.prepare            # de-duplication, 2048-px cache, time-block splits -> data/splits.csv
python -m src.fakeprod.features --variant gray   # frozen multi-scale embeddings
.\run_pipeline.ps1                        # all experiments (resumable; stages in configs/pipeline_stages*.json)
python -m src.fakeprod.antioverfit        # view / standardisation / regularisation comparison
python -m src.fakeprod.consensus          # final model: predictions and models/deploy/*.npz
python phase3_adidas_real_vs_fake/evaluate.py   # final accuracy per class and zoom level
```

`evaluate.py` only needs the saved predictions in `results/adidas/` and runs without the datasets.

## Results

| Class | 2x zoom | 5x zoom | 10x zoom |
|---|---|---|---|
| Real Adidas | 74.8% | 76.9% | 88.97% |
| Fake Adidas | 60.8% | 75.7% | 92.54% |

Over 2x and 5x: balanced accuracy 72.1%, AUC 0.81. The 10x zoom level gives the best result for both classes; with fake
as the positive class it reaches precision 90.2%, recall 92.54%, specificity 88.97% and F1 91.36%
([`../results/report_numbers/adidas_10x.json`](../results/report_numbers/adidas_10x.json)). The development tables (encoders, views, input variants,
classifier heads, zoom levels, robustness) are in [`../results/adidas/`](../results/adidas/).
