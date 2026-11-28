# Phase 1 - Microstructural change in cookies and biscuits over seven days

**Question:** can a phone camera see microstructural change at all?

A cookie and a biscuit were photographed twice a day (10 am and 10 pm) for seven days with a smartphone and a clip-on
10x macro lens under fixed lighting. After removing blurred and duplicate photographs, 3,119 images remained. Days 1-2
are labelled **new**, days 3-4 **mid** and days 5-7 **old**; the task is to tell the age from the surface texture alone.
The images were split into training, validation (466) and test (309) sets stratified by day.

The original photographs are kept locally in `data/raw/phase1_biscuits/` (`set1_sep2026/` and
`set2_oct2026/`).

## Folder contents

| Path | Content |
|---|---|
| `src/data/build_unified_manifest.py` | Inventory of both photo sets, quality checks (blur, duplicates), day-stratified splits |
| `src/data/prepare_cache.py` | 512-px image cache used for training |
| `src/models/train_v2.py` | ConvNeXt-Tiny (224 and 384 px) and EfficientNet-B3 fine-tuning, test-time augmentation and weighted ensemble |
| `src/models/glcm_features_v2.py` | GLCM texture features (96 values per image), texture-only classifiers and CNN + GLCM fusion |
| `src/data/preprocess.py`, `src/data/build_manifest.py`, `src/models/train_baseline.py` | Initial six-class ResNet-50 baseline |
| `src/models/low_level_features.py` | Early HOG / GLCM texture experiment on the first photo set |
| `src/models/gradcam_analysis.py` | Grad-CAM maps for the baseline network |
| `app.py` | Streamlit demo that predicts the age class of a biscuit photograph |
| `data/unified_manifest.csv`, `data/v2_splits/` | Image inventory and the train / validation / test split (paths relative to the repository root) |
| `results/v2/` | Metrics, confusion matrices and training curves of the final Phase 1 models |
| `results/v1_baseline/` | Results of the initial ResNet-50 baseline |
| `results/random_test_results/` | Predictions on new photographs taken outside the dataset |

## Run

From the repository root:

```powershell
python phase1_biscuit_microstructure/src/data/build_unified_manifest.py
python phase1_biscuit_microstructure/src/data/prepare_cache.py
python phase1_biscuit_microstructure/src/models/train_v2.py
python phase1_biscuit_microstructure/src/models/glcm_features_v2.py
streamlit run phase1_biscuit_microstructure/app.py
```

Checkpoints are written to `phase1_biscuit_microstructure/models/` (not committed: several files exceed GitHub's
100 MB limit) and results to `phase1_biscuit_microstructure/results/`.

## Results (309 held-out test images)

| Model | Test accuracy | Weighted F1 |
|---|---|---|
| ConvNeXt-Tiny + test-time augmentation | 94.17% | 0.9398 |
| CNN + GLCM fusion (random forest) | 93.20% | 0.9311 |
| CNN + GLCM fusion (XGBoost) | 92.88% | 0.9276 |
| ConvNeXt multi-resolution ensemble | 92.56% | 0.9248 |
| ConvNeXt-Tiny | 92.56% | 0.9229 |
| EfficientNet-B3 | 88.03% | 0.8792 |
| GLCM texture features only (XGBoost) | 79.94% | 0.7951 |
| Initial ResNet-50 baseline (six classes) | 61.95% | 0.5883 |
