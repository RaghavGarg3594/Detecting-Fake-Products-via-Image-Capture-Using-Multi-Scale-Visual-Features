# PROJECT_UNDERSTANDING.md

> Note: folder names in this document are the names of the datasets as delivered. In the repository the photographs are
> in `data/raw/phase1_biscuits/` (set1_sep2026 = "photos raghav", set2_oct2026 = "new set of photos") and
> `data/raw/phase3_phase4_socks/` (raghav_cmf_phone1, shashwat_galaxy_s23).

**Project:** Detecting Fake Products via Image Capture Using Multi-Scale Visual Features
**Team:** Raghav Garg (2310110697), Shashwat Rajan (2510111019) | **Advisor:** Sumit Shekhar | **Panel:** 3
**Written:** 27 Nov 2026 (Step 0, before any training; updated the same day with the team's answers, see §4.5). Every number below was measured with `src/fakeprod/inventory.py` → `data/manifest_fakeprod.csv` (4,851 rows, 53 columns) plus the analysis commands logged in `RESULTS_LOG.md`.

---

## 1. TL;DR: the eight things that matter most

1. **There are no 100x images.** The folders are labelled **10x**, and EXIF confirms these are ordinary phone zoom shots: Raghav's are a 10x digital crop on the main camera (260 mm-equivalent), and Shashwat's are the Galaxy S23 3x telephoto plus digital zoom (`DigitalZoomRatio = 10.04`). No microscope or clip-on lens appears in the metadata. **All data is normal-smartphone data.** That helps our "no microscope needed" claim, but it means we **cannot run a true 100x / Entrupy-style comparison**. **Team confirmed (27 Nov): the highest zoom is 10x, not 100x.** The report will therefore compare low zoom (2–3x) vs. mid (5–6x) vs. high phone zoom (10x), and the "100x / microscope" comparison is replaced by "10x phone zoom vs. Entrupy's microscope".
2. **Each class at each zoom was shot in one continuous session.** Everything was captured on **27 Nov 2026 between 13:47 and 16:07**, and every (person, brand, class, zoom) cell is one contiguous block of time. So the class label is fully confounded with capture session (time, light, hand position, which physical item).
3. **The capture conditions alone leak the label.** Without looking at the product at all, a random forest on global image statistics (brightness, contrast, sharpness, noise, colour), run with grouped CV over temporal blocks, reaches these balanced accuracies: **0.99 on Shashwat Adidas, 0.87 on Shashwat Jockey, 0.80 on Raghav Adidas, 0.77 on Raghav Jockey**. On Shashwat's Adidas, **all 111 real images were taken with flash** vs. 0% of fake 5x and 62% of fake 2x. Any accuracy we report has to beat these baselines and has to hold up under mitigation (§7).
4. **Possibly one physical item per class per person** (the team did not specify; treated as a threat to validity). If so, the within-dataset task is really "this sock vs. that sock", not "real vs. fake". **Cross-dataset evaluation (train Raghav → test Shashwat and back) is the only test where the items, phone and session all differ.** It will be the headline generalisation number. *TO CONFIRM: number of distinct products per class.*
5. **322 exact byte-duplicate files** were found, nearly all in Shashwat's 10x Jockey (the "(1).jpg" copies). After removing them, Shashwat's 10x is 500 real / 600 fake.
6. **Shashwat's Jockey images are 33 fps burst frames** (median gap 0.03 s). The 200 fake-3x images come from **2 bursts**, and the 300 fake-6x images from **3**. The effective number of independent views is tiny, so grouping has to be by burst/time block.
7. **Orientation leak (Raghav):** 67 of Raghav's fake-10x images are portrait (3072×4096), while every real-10x image is landscape. This must be normalised.
8. **Missing inputs:** the three Entrupy reference PDFs, the professor's list of suggested model combinations, and an abstract for *this* (fake-product) project are **not in the folder** (details in §9).

---

## 2. What we are actually building

A binary **Real vs. Fake** classifier for garment products, photographed with an **ordinary smartphone camera** at several zoom levels. The thesis is that **multi-scale visual cues** (global layout and logo at low zoom, knit/stitch texture at mid zoom, fibre-level micro-structure at high zoom) can separate genuine from counterfeit **without the microscope attachment that Entrupy needs**.

- **Phase 1:** Adidas vs. Fake Adidas (socks), zoom 2x and 5x, ~200 images per person.
- **Phase 2:** Jockey vs. Fake Jockey (socks/innerwear fabric), zoom 3x / 6x / "100x" (actually **10x**), ~2,000 images per person.

### History of this repo (what is "done")
The current repo is a **different project**: the mid-semester work *"Microstructural Distinguishment of Items Using Timeline-Based Change Detection"* (cookie/biscuit age classification, 3 classes, ConvNeXt-T + TTA 94.17% on a 309-image test set). PROJECT.md records that the **original proposal (25–30 Jul 2026) was "Detecting Fake Products via Image Capture"**, that the advisor shared Entrupy patents **US11151583B2** and **EP3129896B1** on 28 Jul 2026, and that the project pivoted to food-ageing on 22 Aug. The final phase returns to the original counterfeit-detection goal.

| Component | Status | Reusable for the final phase? |
|---|---|---|
| Food-ageing dataset, manifests, splits (`data/cached_512`, `data/v2_splits`, `photos raghav/`, `new set of photos/`) | done | **No** (different task); keep as legacy |
| `src/models/train_v2.py` (timm training loop, AMP, cosine LR, TTA, ensemble) | done | Partly: training-loop ideas; the splitting/selection logic has to be rewritten |
| `src/models/glcm_features_v2.py` (96-d multi-scale GLCM) | done | **Yes**: a handcrafted texture branch |
| `src/models/gradcam_analysis.py`, `app.py` (Streamlit + Grad-CAM) | done | Yes, after adapting to binary labels |
| `src/illumination/*`, `third_party/CoTF` (illumination correction) | experimental | Possibly, for capture-condition mitigation |
| Real/Fake datasets (Adidas, Jockey × Raghav, Shashwat) | **collected 27 Nov 2026**, extracted to `data/raw/` | This is the new data |
| Real/Fake pipeline, experiments, report | **missing**: everything in Phases 1–2 | to build in `src/fakeprod/` |

---

## 3. The datasets (measured)

### 3.1 Folder structure
```
data/raw/Real vs fake dataset by raghav/
    Adidas and fake adidas/{Adidas, Fake adidas}/{2x, 5x}/IMG_20261127_HHMMSSmmm.jpg
    Jockey and fake jockey/{Jockey, Fake jockey}/{3x, 6x, 10x}/IMG_...jpg
data/raw/FakeVsReal by shashwat/
    {Adidas 2x, Adidas 5x, Fake adidas 2x, Fake adidas 5x,
     Jockey 3x, Jockey 6x, Jockey10x, fake jockey3x, fake jockey6x, FakeJockey10x}/20261127_HHMMSS[_NNN].jpg
```
Zoom, class, brand and person are all parsed from the folder names (100% coverage). Raghav's data came in 4 Drive zip parts (all merged). Shashwat's came in 1 part. All 4,851 files are JPEG, all decode correctly, and none are corrupted.

### 3.2 Counts vs. what the team expected

| Person | Brand | Zoom | Real (files) | Fake (files) | Expected | Notes |
|---|---|---|---|---|---|---|
| Raghav | Adidas | 2x | 50 | 50 | 50/50 | ✓ |
| Raghav | Adidas | 5x | 50 | 50 | 50/50 | ✓ |
| Raghav | Jockey | 3x | 200 | 200 | 200/200 | ✓ |
| Raghav | Jockey | 6x | **301** | 300 | 300/300 | +1 real |
| Raghav | Jockey | 10x ("100x") | **503** | **503** | 500/500 | +3 each; 67 fake images are portrait |
| Shashwat | Adidas | 2x | **53** | **52** | 50/50 | |
| Shashwat | Adidas | 5x | **58** | **53** | 50/50 | |
| Shashwat | Jockey | 3x | **208** (206 unique) | 200 | 200/200 | 2 exact duplicate pairs |
| Shashwat | Jockey | 6x | 300 | 300 | 300/300 | ✓ |
| Shashwat | Jockey | 10x ("100x") | **569 (500 unique)** | **851 (600 unique)** | 500/500 | 69 + 251 exact duplicates ("(1).jpg" copies) |
| **Total** | | | | | | **Raghav 2,207; Shashwat 2,644 files / 2,322 unique; all 4,851 files / 4,529 unique** |

Adidas: about 200 (R) and 216 (S) images, roughly balanced per zoom. Jockey: 2,007 (R) and 2,206 unique (S). **Magnification imbalance:** 3x:6x:10x ≈ 2:3:5 in both datasets, and in Shashwat's 10x the fakes outnumber the reals 600:500. Stratification will be by class × zoom, and we'll report pooled and per-zoom metrics.

### 3.3 What the photos show (visual inspection, `results/dataset_analysis/contact_*.jpg`)
- The products are **socks**. **Raghav:** white socks on a beige/brown cloth surface, landscape. At 2x the whole sock and the **printed "adidas" logo** are visible (the fake logo looks different). 5x shows knit/cuff close-ups. Jockey 3x/6x show sock regions with background visible, and 10x shows the knit micro-pattern filling the frame.
- **Shashwat:** portrait, **fabric fills the frame at every zoom, no logo, no background** (with a few exceptions showing a wooden surface). **The real Adidas sock looks grey and the fake mostly white.** That's a possible product-colour difference (or an exposure/flash effect, see §4). *TO CONFIRM: are the real and fake Adidas socks the same colour variant?*
- **So the two datasets are very different domains:** different phone, framing, background, product regions and possibly product variants. Cross-dataset transfer will be hard, and that is the honest test.

### 3.4 Duplicates and bursts (perceptual hashing + timestamps)
- 322 exact MD5 duplicates (to be dropped; one copy kept).
- pHash (64-bit, on 1024-px copies) near-duplicate clusters within a cell at Hamming ≤10: e.g. Shashwat Jockey fake 3x has **3 clusters for 200 images**, fake 6x has 15/300, real 10x 63/500. Raghav Jockey 10x has 459/503 (more varied, handheld scanning at ~2 shots/s).
- **Cross-zoom near-duplicates:** 23 pHash pairs (≤8) between Raghav real-Jockey 3x and 6x, so the same item and region were shot at two zooms. Groups therefore have to span zoom levels. Note that pHash is unreliable on low-texture white fabric (false positives appear at ≤12), so **time-based grouping is the primary method** and pHash is only a check.
- Capture rhythm (median gap between consecutive shots): Raghav 0.4–0.7 s (continuous handheld shooting); Shashwat Adidas ~2–3 s (separate shots); Shashwat Jockey **0.03 s (burst mode)**.

---

## 4. Capture conditions

### 4.1 Extracted from EXIF (100% EXIF coverage)

| | Raghav | Shashwat |
|---|---|---|
| Phone | **CMF by Nothing Phone 1** (MediaTek Camera App) | **Samsung Galaxy S23** (fw S911BXXSAFZI1) |
| Lens used | main camera, f/1.8, 4.73 mm, for **every** zoom | main f/1.8 5.4 mm for 2x/3x/5x/6x; **telephoto f/2.4 7 mm for 10x** |
| How zoom was achieved | **digital crop** (35 mm-equiv. 50 / 131 / 78 / 156–158 / 260 mm for 2/5/3/6/10x; DigitalZoomRatio not written) | **digital zoom** on main (DigitalZoomRatio 2.0 / 5.03 / 3.0 / 6.07); **10x = 3x optical tele + digital** (ratio 10.04) |
| Resolution | 4096×3072 (12.6 MP); 67 fake-10x frames are 3072×4096 | 4000×1848 (7.4 MP, 19.5:9 frame) at every zoom |
| Orientation tag | 1 (landscape) | 6 (rotated 90°, so portrait when displayed) |
| Flash | off except 1 image | **fired on 149 images: all 111 real Adidas (100% of 2x and 5x), 32 fake Adidas 2x (62%), 0 fake Adidas 5x, 6 real Jockey 3x** |
| ISO (median) | 100–185 | 25–80 |
| Exposure (median) | ~1/100 s | 1/2000–1/50 s; **real Adidas ~1/2000 s (flash) vs. fake 5x 1/50 s** |
| White balance | auto | auto |
| Date / sessions | 27 Nov 2026, 13:47–15:20, 10 sessions (gap >60 s) | 27 Nov 2026, 14:34–16:07, 11 sessions |

Flash figures use the EXIF Flash "fired" bit.

### 4.2 Capture timeline (class ≡ session)
| Time (27 Nov) | Raghav | Shashwat |
|---|---|---|
| 13:47–13:51 | Adidas real 2x → real 5x → fake 5x → fake 2x | |
| 14:02–14:30 | Fake Jockey 3x → 6x → 10x | |
| 14:34–15:01 | | Fake Adidas 5x, then 2x |
| 14:47–14:59 | Real Jockey 3x, 6x | |
| 15:02–15:19 | Real Jockey 10x (15:13–15:19) | Real Adidas 5x, then 2x |
| 15:23–15:28 | | Real Jockey 3x, 6x (~30 s bursts) |
| 15:46–15:47 | | Fake Jockey 3x, 6x |
| 15:57–16:07 | | Real Jockey 10x, then Fake Jockey 10x |

Each cell was captured in a single sitting, so real and fake never share a session. Daylight changes across 13:47–16:07 (late afternoon) are a plausible source of the ISO and brightness differences.

### 4.3 Measured image statistics (medians, on 1024-px copies; full table in `results/dataset_analysis/capture_stats_median.csv`)

| Person | Brand | Zoom | Brightness R / F | Contrast R / F | Sharpness (Lap. var.) R / F | Approx. CCT (K) R / F |
|---|---|---|---|---|---|---|
| Raghav | Adidas | 2x | 160 / 160 | 55 / 45 | 191 / 173 | 5741 / 5764 |
| Raghav | Adidas | 5x | 162 / 170 | 52 / 37 | 77 / 55 | 6503 / 6556 |
| Raghav | Jockey | 3x | 177 / 173 | **20 / 33** | 117 / 149 | 6132 / 6358 |
| Raghav | Jockey | 6x | 182 / 175 | **15 / 30** | 36 / 58 | 6250 / 6472 |
| Raghav | Jockey | 10x | 179 / 181 | 14 / 16 | 11 / 11 | 6076 / 6075 |
| Shashwat | Adidas | 2x | 137 / 141 | 16 / 20 | **69 / 226** | 6263 / 6297 |
| Shashwat | Adidas | 5x | **139 / 180** | 11 / 20 | 64 / 53 | 6186 / 6290 |
| Shashwat | Jockey | 3x | 180 / 183 | 17 / 16 | 25 / 22 | 6270 / 6247 |
| Shashwat | Jockey | 6x | 189 / 194 | 9 / 8 | 11 / 10 | 6299 / 6274 |
| Shashwat | Jockey | 10x | 195 / 195 | 5 / 5 | 21 / 18 | 6504 / 6385 |

Bold marks large real/fake gaps. Some of these may reflect the products themselves (e.g. contrast from background visibility or logo, sock colour), not only capture. Backgrounds: Raghav uses a beige cloth that is often visible at 2x/3x/6x (border std 15–59); Shashwat's frames are mostly fabric-only.

### 4.4 Capture-only leakage test (preliminary)
Classifiers that **never look at product content**, only global statistics. CV: StratifiedGroupKFold(5), groups = 8 contiguous time blocks per class×zoom cell. Balanced accuracy (chance = 0.50); saved in `results/dataset_analysis/capture_only_leakage_prelim.csv`.

Single values = the better of logistic regression / random forest; pairs = LR / RF.

| Dataset | Brightness only | Colour only | EXIF (ISO, exposure, flash) | All image stats (LR / RF) |
|---|---|---|---|---|
| Raghav Adidas | 0.56 | 0.50 | 0.69 / **0.81** | 0.79 / 0.80 |
| Raghav Jockey | 0.53 | 0.61 | **0.80** / 0.76 | 0.72 / 0.77 |
| Shashwat Adidas | **0.84** | 0.71 | **0.85** | **0.98 / 0.99** |
| Shashwat Jockey | 0.56 | 0.70 | 0.57 | 0.68 / **0.87** |

**Conclusion:** the leak is real and large, especially for Shashwat's Adidas (flash, exposure and brightness). Mitigations are planned in §7, and we will re-run this test on the mitigated inputs and report the gap between deep models and the capture-only baseline.

### 4.5 Team-provided description (team answers, 27 Nov 2026)
| Field | Value |
|---|---|
| Phone used by Raghav | Same as the initial (mid-sem) setup, per the team. EXIF: **CMF by Nothing Phone 1** |
| Phone used by Shashwat | Same as the initial setup, per the team. EXIF: **Samsung Galaxy S23** |
| How zoom was achieved | **Team: the zoom levels are 2x/5x (Adidas) and 3x/6x/10x (Jockey); the highest is 10x, not 100x.** EXIF: in-camera digital zoom (Raghav, main lens); Shashwat 10x = S23 3x telephoto + digital zoom |
| Lighting | **Team: same as the initial setting.** The mid-sem report describes it as indoors, two LED lights + one table lamp (Raghav's fixed setup). EXIF: afternoon 13:47–16:07; flash fired only on Shashwat's real Adidas (and 32 fake-2x frames) |
| Background / surface | **Team: same as the initial setting.** Visible in images: beige cloth (Raghav), occasional wooden surface (Shashwat); most Shashwat frames are fabric-only |
| Distance and camera handling | **Team: same as the initial setting** (handheld smartphone; shot cadence: Raghav continuous ~2 shots/s, Shashwat Jockey 33 fps burst) |
| Adidas real vs. fake colour | **Team: both socks are white; the grey look of Shashwat's real Adidas is a colour-grading/exposure artefact.** Consistent with EXIF (real frames shot with flash at 1/2000 s) → treated as a capture-condition leak to be neutralised |
| Source of products, distinct items per class, photos per item | **TO CONFIRM WITH TEAM** (treated as unknown; the analysis assumes the worst case of one item per class per person) |
| Dates / sessions | EXIF: single day 27 Nov 2026; 10 (Raghav) / 11 (Shashwat) sessions at gap >60 s |
| Focus mode, HDR, filters, editing | **TO CONFIRM WITH TEAM** (EXIF: auto WB, no editing-software tag) |

---|---|
| Phone used by Raghav | **TO CONFIRM WITH TEAM** (EXIF says CMF by Nothing Phone 1) |
| Phone used by Shashwat | **TO CONFIRM WITH TEAM** (EXIF says Samsung Galaxy S23) |
| How zoom was achieved (2x, 5x, 3x, 6x, "100x") | **TO CONFIRM WITH TEAM** (EXIF: in-app digital/hybrid zoom; folders say 10x, not 100x; was a clip-on lens used?) |
| Lighting (natural / indoor / flash / lamp, time of day) | **TO CONFIRM WITH TEAM** (EXIF: afternoon 13:47–16:07; flash only on Shashwat's real Adidas) |
| Background / surface | **TO CONFIRM WITH TEAM** (visible: beige cloth for Raghav, occasional wooden surface for Shashwat) |
| Distance and camera handling (handheld / tripod / stand) | **TO CONFIRM WITH TEAM** (shot cadence suggests handheld continuous shooting) |
| Source of real and fake products (store / online), how many items | **TO CONFIRM WITH TEAM** |
| Distinct products per class, photos per product | **TO CONFIRM WITH TEAM** (critical for grouping) |
| Dates and number of capture sessions | **TO CONFIRM WITH TEAM** (EXIF: single day 27 Nov 2026; 10 sessions for Raghav and 11 for Shashwat at gap >60 s) |
| Focus mode, HDR, filters, editing | **TO CONFIRM WITH TEAM** (EXIF: auto WB, no editing software tag; Shashwat burst mode on Jockey) |
| Same physical products shared between Raghav and Shashwat? | **TO CONFIRM WITH TEAM** |
| Do the Adidas real/fake socks differ in colour (grey vs. white)? | **TO CONFIRM WITH TEAM** |

---

## 5. The professor's suggested combinations
**Not available as a file** (the team says they are "somewhere in notes"). Searched every .md/.tex/.py/.docx/.pdf. The only advisor recommendations on record (PROJECT.md) are from the food-ageing phase: higher resolution, GLCM texture fusion with CNN features, ConvNeXt/EfficientNet, cosine-annealing LR, heavy augmentation, and the Entrupy-inspired "multi-scale low-level ROI texture descriptors + voting ensemble". These are treated as the advisor's combinations and are all run: (a) CNN + GLCM fusion, (b) ConvNeXt / EfficientNet at higher resolution, (c) cosine LR + heavy augmentation, (d) multi-scale ROI texture descriptors + voting ensemble (Entrupy-style).

## 6. The Entrupy references
The three Entrupy references the advisor shared (28 Jul 2026) are named in the mid-sem report (`docs/midsem_report.md` §3.1): **US11151583B2**, **EP3129896B1** and **EP4449351A1**. The PDFs themselves are not in the folder. The report summarises them (patent texts looked up online) together with Entrupy's peer-reviewed paper (Sharma et al., KDD 2017).

---

## 7. Bugs, leakage risks and weak points

### 7.1 In the new data (must handle)
| Risk | Evidence | Plan |
|---|---|---|
| **Class ≡ session ≡ (probably) item** | each class×zoom cell is one contiguous session | Group CV by **temporal blocks** with a purge gap at boundaries; make **cross-dataset** evaluation the primary generalisation test; state the limitation clearly |
| Burst near-duplicates | Shashwat Jockey 33 fps; 2–3 bursts per cell | Groups = time clusters (gap >2 s), split into contiguous blocks; drop exact duplicates; at evaluation, also report per-burst (majority-vote) accuracy |
| Same item/region across zooms | 23 cross-zoom pHash pairs (Raghav real 3x↔6x) | Within a person/brand/class, group blocks across zooms by time order; cross-zoom experiments test on a different zoom (so a different session) |
| Flash/exposure leak (Shashwat Adidas) | 100% flash on real, 0% on fake 5x; median brightness 139 vs. 180 at 5x | Per-image photometric normalisation (gray-world WB + luminance standardisation), strong brightness/contrast/gamma augmentation, grayscale variant, brightness-matched subsampling ablation; re-run capture-only test |
| Orientation leak (Raghav fake 10x) | 67 portrait images, fake class only | EXIF-transpose, then rotate every image to landscape; random 90° rotations in augmentation |
| Resolution / aspect difference between datasets | 4096×3072 vs. 4000×1848 | Pre-cache to fixed long side; random/centre square crops; patch-based models |
| Magnification imbalance | 3x:6x:10x ≈ 2:3:5; Shashwat 10x 500 R / 600 F | Stratify by class×zoom; report pooled and per-zoom; balanced accuracy; class-weighted loss |
| Background visible only in some cells | Raghav 2x/3x/6x border std up to 59 | Centre-crop / patch ablation (does accuracy survive when the background is removed?) |
| Product colour difference (Shashwat Adidas grey vs. white?) | visual | Grayscale ablation; confirm with team |
| Tiny effective sample size | Adidas ~100/class; Shashwat Jockey ≈ 3–15 independent bursts per cell | Stratified group k-fold, repeated seeds, mean ± std and 95% CIs; frozen-feature models (DINOv2/CLIP + LR/SVM) as primary for Adidas |

### 7.2 In the existing (food-ageing) code
- `build_unified_manifest.py::create_day_stratified_split` splits at **image level** within each day, so burst shots and consecutive frames of the same specimen land in both train and test (leakage). The resulting test set is also badly skewed (Day 5: 159 test images vs. Day 2: 9).
- `train_v2.py` stores and compares `test_metrics` across experiments, and the ensemble/TTA runs are evaluated on the test set. The "best model" headline numbers appear to be **selected on the test set** (selection bias). I won't reuse this selection logic.
- GLCM baseline (`glcm_features_v2.py`): the scaler is correctly fit on train only. XGBoost uses the validation set for early stopping, which is fine.
- Repo hygiene: `.gitattributes` sends all `*.jpg`/`*.pth` to Git LFS, and `.gitignore` does **not** exclude `data/raw/` (7 GB). Model checkpoints are duplicated in `models/` and `models/v2/` (~840 MB). Analysis scripts live in `results/`. `README.md` describes the old project. `requirements.txt` lacks PyWavelets. A git remote already exists (`RaghavGarg3594/Microstructural-Distinguishment-of-Items`), so we can push to it or create a new repo.

---

## 8. Hardware and resulting settings
- **GPU:** NVIDIA GeForce RTX 4060 Laptop, **8 GB VRAM** (about 1 GB already in use by the desktop), CUDA 12.4 via torch 2.6.0.
- **CPU:** 20 logical cores. **RAM:** 25.5 GB. **Disk:** ~32 GB free after extraction.
- Python 3.13 venv with timm 1.0.30, scikit-learn 1.9, xgboost 3.4, scikit-image, PyWavelets, pytorch-grad-cam, python-docx. Missing: open_clip/transformers (not needed; timm provides DINOv2 and CLIP backbones).

Settings: AMP (fp16) everywhere; images **pre-cached once at 1024-px long side** (raw decode is the bottleneck: ~3 MB JPEGs); DataLoader 8 workers.
- Fine-tuning at 224 px: ResNet50 / EfficientNet-B0–B2 / ConvNeXt-T / DenseNet121 / MobileNetV3-L / ViT-S,B / DeiT-S / Swin-T with **batch 32**. At 384 px or EfficientNet-B3@300: **batch 12–16** with grad accumulation.
- Frozen features: DINOv2 ViT-S/14 and ViT-B/14 (ViT-L/14 in fp16, batch 8, if it fits), CLIP ViT-B/16, and ConvNeXt multi-stage pooled features, followed by LR / SVM / XGBoost heads. These are cheap enough for repeated k-fold × multi-seed runs.
- Rough budget: one 5-fold × 3-seed fine-tuning sweep of one backbone on Jockey (~4k images, 224 px) ≈ 30–60 min. The full plan is a multi-hour run, done in background jobs with checkpoints.

---

## 9. Proposed evaluation protocol (to apply in Phase 1, then Phase 2)
1. **Clean:** drop exact duplicates, EXIF-transpose, rotate to landscape, cache at 1024 px. Record zoom / person / brand / label / timestamp / burst / time-block metadata for every image.
2. **Groups:** time clusters (gap >2 s) merged into **contiguous temporal blocks** per (person, brand, label); groups span zoom levels.
3. **Held-out test:** per dataset, a fixed set of temporal blocks per class×zoom (~20%), with a purge margin, **never used for training, tuning, early stopping or selection**. All tuning uses StratifiedGroupKFold(5) on the remainder (nested where needed). Seeds {0, 1, 2}, mean ± std and 95% CI.
4. **External test:** train on Raghav → test on Shashwat, and vice versa, per phase and per zoom. Combined training uses grouped CV across both.
5. **Baselines that every model must beat:** majority class, capture-only statistics classifier (§4.4), handcrafted texture (LBP/GLCM/Gabor/FFT/wavelet) + SVM.
6. **Independent re-evaluation:** a separate `evaluate_independent.py` that reloads checkpoints, rebuilds preprocessing from scratch and recomputes all metrics. Any mismatch with training-time numbers blocks progress until fixed.
7. **Magnification study:** per-zoom metrics; train on zoom A → test on zoom B; all-zoom vs. single-zoom; multi-zoom fusion **at the session/burst level** (true same-item pairing across zooms isn't available, see §7.1); capture-robustness tests (blur, darkening, noise, JPEG).

## 10. Open items
Items still marked **TO CONFIRM WITH TEAM** (§4.5): product source, number of distinct items per class, focus/HDR settings. The work proceeds with the defaults described above.
