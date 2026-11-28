# Phase 2 - The same idea under different capture conditions

Phase 1 used controlled photographs. Here the Phase 1 models are tested on new biscuit photographs taken at 4x and 8x zoom
under twelve conditions (40-50 photographs each), with a controlled 10x sequence as reference:

| Category | Conditions |
|---|---|
| Lighting | low light, high light |
| Blur | no blur, slight blur, high blur |
| Environment | indoors at home, outdoors in sunlight |
| Surface orientation | flat, tilted |
| Composition | one biscuit, half biscuit, two biscuits |

Models: **Model 1** ConvNeXt-Tiny (224 px), **Model 2** ConvNeXt-Tiny-384 with GLCM fusion, **Model 3** EfficientNet-B3.
Lighting was then addressed with two published methods: intrinsic image decomposition (albedo) and CoTF exposure
correction, applied at test time only or with the model retrained on corrected images.

## Code

| File | Purpose |
|---|---|
| `setup_illumination_tools.py` | Installs the intrinsic-decomposition package and clones CoTF into `third_party/` (not committed) |
| `src/illumination/` | Albedo extraction and exposure-correction wrappers |
| `src/models/train_illumination_robust.py` | Training with illumination transforms |
| `scripts/run_full_illumination_study.py`, `scripts/eval_illumination.py` | Test-time correction study |
| `scripts/train_cotf_experiment.py`, `scripts/train_cotf_efficientnet.py` | Retraining on exposure-corrected images |
| `scripts/make_charts.py`, `scripts/plot_illumination_summary.py`, `scripts/make_report.py` | Charts and the results document |

These scripts use the Phase 1 splits and checkpoints (`../phase1_biscuit_microstructure/data/v2_splits/` and
`.../models/v2/`), so run Phase 1 first.

## Results

Average accuracy over the twelve conditions:

| Zoom | Model 1 | Model 2 | Model 3 |
|---|---|---|---|
| 4x | 64.6% | 56.7% | 56.2% |
| 8x | 67.8% | 60.2% | 59.4% |
| 10x | 76.6% | 67.8% | 67.9% |
| Average | 69.7% | 61.6% | 61.2% |

Easiest condition: no blur at 10x (90.2%, Model 1); hardest: high blur at 4x (39.0%). Retraining Model 1 with exposure
correction raised the full-test accuracy from 92.6% to 95.2% and the 10x-sequence accuracy from 85.1% to 89.2%;
correction applied only at test time lowered the accuracy. Full tables and charts: [`results/`](results/) and the
results document `results/image_recognition_experimental_results_comparison.docx`.
