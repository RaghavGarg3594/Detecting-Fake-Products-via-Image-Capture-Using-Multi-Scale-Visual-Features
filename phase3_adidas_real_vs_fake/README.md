# Phase 3 - Real vs fake Adidas

Real and counterfeit Adidas socks photographed by both authors with their own phones at **2x** and **5x** zoom
(416 distinct photographs; see [`../data/README.md`](../data/README.md)). The code is the shared multi-scale pipeline in
[`../src/fakeprod/`](../src/fakeprod/); Phase 4 (Jockey) uses exactly the same code and settings.

## Method in short

1. Orientation fix, resize to 2048 px, grayscale normalisation (grey-world white balance + luminance standardisation).
2. 23 square crops at four scales: 1 global, 6 mid (1/2), 8 fine (1/4), 8 micro (1/8 of the shorter side).
3. Frozen DINOv2-B and DINOv2-L embeddings of every crop; global embedding joined with the mean of the local crops.
4. Feature standardisation per camera and zoom level.
5. Class-balanced ridge classifier (C = 1) per encoder; the two probabilities of fake are averaged; fake if >= 0.5.
6. Final evaluation: train on the photographs of one phone, test on all photographs of the other phone, both directions.

## Run

From the repository root (the datasets must be in `data/raw/`):

```powershell
python -m src.fakeprod.inventory          # inventory, EXIF and image statistics -> data/manifest_fakeprod.csv
python -m src.fakeprod.prepare            # de-duplication, 2048-px cache, time-block splits -> data/splits.csv
python -m src.fakeprod.features --variant gray   # frozen multi-scale embeddings
.\run_pipeline.ps1                        # all experiments (resumable; stages in configs/pipeline_stages*.json)
python -m src.fakeprod.antioverfit        # view / standardisation / regularisation comparison on an unseen phone
python -m src.fakeprod.consensus          # final model: cross-phone predictions and models/deploy/*.npz
python phase3_adidas_real_vs_fake/evaluate.py   # final accuracy per class and zoom level
```

`evaluate.py` only needs the saved predictions in `results/adidas/` and runs without the datasets.

## Results (photographs from a phone not used for training)

| Class | 2x zoom | 5x zoom |
|---|---|---|
| Real Adidas | 74.8% | 76.9% |
| Fake Adidas | 60.8% | 75.7% |

Over both zoom levels: balanced accuracy 72.1%, AUC 0.81. The development tables (encoders, views, input variants,
classifier heads, zoom levels, robustness) are in [`../results/adidas/`](../results/adidas/).
