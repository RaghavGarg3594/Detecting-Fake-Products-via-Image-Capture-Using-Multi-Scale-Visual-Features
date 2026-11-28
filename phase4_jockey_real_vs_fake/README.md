# Phase 4 - Real vs fake Jockey

Real and counterfeit Jockey socks photographed at **3x**, **6x** and **10x** zoom (4,113 distinct photographs, 3,693
after removing burst photographs that cross a time-block boundary). Jockey socks show no logo in the photographed
regions, so the decision rests entirely on the knit texture. The pipeline, settings and evaluation are identical to
[Phase 3](../phase3_adidas_real_vs_fake/README.md); no product-specific tuning was done.

## Run

```powershell
python phase4_jockey_real_vs_fake/evaluate.py   # final accuracy per class and zoom level (from saved predictions)
```

To recompute everything from the photographs, follow the steps in the Phase 3 README (the pipeline processes both
products).

## Results (photographs from a phone not used for training)

| Class | 3x zoom | 6x zoom | 10x zoom |
|---|---|---|---|
| Real Jockey | 56.6% | 53.4% | 87.5% |
| Fake Jockey | 81.4% | 58.5% | 94.3% |

The 10x zoom level stands out (AUC 0.97), while 3x and 6x carry much less information about the knit. Over all zoom
levels: balanced accuracy 76.3%, AUC 0.84. Development tables are in [`../results/jockey/`](../results/jockey/).
