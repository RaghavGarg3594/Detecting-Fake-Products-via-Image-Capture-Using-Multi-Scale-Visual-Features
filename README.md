# Detecting Fake Products via Image Capture Using Multi-Scale Visual Features

B.Tech minor project, Department of Computer Science and Engineering, Shiv Nadar University, Delhi NCR (2026).

**Authors:** Raghav Garg (2310110697), Shashwat Rajan (2510111019)
**Advisor:** Sumit Shekhar · **Panel:** 3
**Report:** [docs/FakeProductDetection_Sumit_Panel3.pdf](docs/FakeProductDetection_Sumit_Panel3.pdf)
**Repository:** https://github.com/RaghavGarg3594/Detecting-Fake-Products-via-Image-Capture-Using-Multi-Scale-Visual-Features

## Overview

Can an ordinary smartphone camera tell a genuine product from a counterfeit, without a microscope or any added tag?
Genuine and counterfeit goods differ in their *microstructure* - the regularity of the knit, the shape of the yarn
loops, the quality of the print - and these differences show up differently at different magnifications. This project
photographs products at several zoom levels, looks at every photograph at several scales (from the whole product down to
small close-up crops), describes each view with frozen self-supervised vision transformers (DINOv2) and classifies the
product as **real** or **fake** with a simple linear classifier. The final model runs as a local web application.

## The five phases

| Phase | Folder | What it does |
|---|---|---|
| 1 | [`phase1_biscuit_microstructure/`](phase1_biscuit_microstructure/) | Can a phone camera see microstructural change at all? Age classification (new / mid / old) of a cookie and a biscuit photographed for seven days at 10x. |
| 2 | [`phase2_multi_condition_experiments/`](phase2_multi_condition_experiments/) | The same models under twelve capture conditions (light, blur, environment, surface, composition) at 4x, 8x and 10x, and illumination correction. |
| 3 | [`phase3_adidas_real_vs_fake/`](phase3_adidas_real_vs_fake/) | Real vs fake Adidas socks at 2x, 5x and 10x zoom. |
| 4 | [`phase4_jockey_real_vs_fake/`](phase4_jockey_real_vs_fake/) | Real vs fake Jockey socks at 3x, 6x and 10x zoom (no logo: texture only). |
| 5 | [`phase5_web_app/`](phase5_web_app/) | Local web application (Streamlit) that classifies uploaded photographs. |

Phases 3-5 share the multi-scale pipeline in [`src/fakeprod/`](src/fakeprod/).

## Results

**Phase 1** (309 held-out images, three age classes): ConvNeXt-Tiny with test-time augmentation **94.17%**,
DINOv2 93.20%, texture features alone 79.94%.

**Phase 2** (twelve capture conditions, base model ConvNeXt): average accuracy 64.6% at 4x, 67.8% at 8x and 76.6% at
10x. Retraining end-to-end on CoTF exposure-corrected images raised the 10x accuracy from 85.14% to 89.19% and the overall
test accuracy from 92.56% to 95.15%; intrinsic albedo input fell to about 31%.

**Phases 3 and 4** - final accuracy for each class and zoom level:

| Product | Class | 2x | 5x | 10x |
|---|---|---|---|---|
| Adidas | Real | 74.8% | 76.9% | 88.97% |
| Adidas | Fake | 60.8% | 75.7% | 92.54% |

| Product | Class | 3x | 6x | 10x |
|---|---|---|---|---|
| Jockey | Real | 56.6% | 53.4% | 87.5% |
| Jockey | Fake | 81.4% | 58.5% | 94.3% |

At 10x, with fake as the positive class, Adidas reaches precision 90.2% and F1 91.36%, and Jockey precision 89.1% and
F1 91.6%.

Combining a global view with close-up crops beats either alone, standardising the features per camera and zoom level is
the most useful single step, and the 10x zoom level is the most reliable for both products.
Details: Chapter 6 of the report and [`results/`](results/).

## Repository structure

```
Detecting-Fake-Products-via-Image-Capture-Using-Multi-Scale-Visual-Features/
├── README.md, LICENSE, requirements.txt, .gitignore, run_pipeline.ps1
├── configs/                          pipeline settings (protocol, hyper-parameters, pipeline stages)
├── data/                             (raw photographs kept locally, not on GitHub)
│   ├── raw/phase1_biscuits/          all cookie and biscuit photographs (phases 1-2)
│   ├── raw/phase3_phase4_socks/      all real and fake Adidas and Jockey photographs, both phones (phases 3-4)
│   └── manifest, splits, samples     sock photo inventory, time-block splits, small demo photos
├── src/fakeprod/                     shared multi-scale pipeline for phases 3-5
├── phase1_biscuit_microstructure/    phase 1 code, splits, demo app and results
├── phase2_multi_condition_experiments/  phase 2 code and results
├── phase3_adidas_real_vs_fake/       phase 3 README and final evaluation
├── phase4_jockey_real_vs_fake/       phase 4 README and final evaluation
├── phase5_web_app/                   local web application and screenshot
├── models/deploy/                    final classifier weights used by the web app (< 1 MB)
├── results/                          result tables (CSV/JSON) for phases 3-4 and the numbers used in the report
└── docs/                             final report (PDF), abstract, figures, report source, notes
```

## Setup

Tested with Python 3.13 on Windows 11 with an NVIDIA RTX 4060 Laptop GPU (8 GB). A GPU is recommended for training; the
web app also runs on the CPU (more slowly).

```powershell
python -m venv .venv
.venv\Scripts\pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\pip install -r requirements.txt
```

The DINOv2 encoders are downloaded automatically from the Hugging Face hub by `timm` the first time they are used
(about 1.5 GB in total, cached afterwards).

## Run

Web application (phase 5), from this folder:

```powershell
.venv\Scripts\streamlit run phase5_web_app/app.py
```

Open http://localhost:8501, choose the product and the zoom level, and upload photographs (or try the sample photographs
in `data/samples/`). Adidas offers 2x, 5x and 10x; photographs taken at 10x are analysed with the 5x Adidas classifier, so
they follow the same path as the 5x option.

Final evaluation of phases 3 and 4 from the saved predictions:

```powershell
.venv\Scripts\python phase3_adidas_real_vs_fake/evaluate.py
.venv\Scripts\python phase4_jockey_real_vs_fake/evaluate.py
```

The full pipeline (uses the photographs in [`data/raw/`](data/README.md)) is started with `run_pipeline.ps1`; the
individual steps are listed in the phase 3 README. Phases 1 and 2 have their own instructions in their folders. The
report is rebuilt with `python docs/report_source/build_final.py` (needs a LaTeX installation).

## Data and model weights

The original photographs of the project (8,045 JPEG files, about 15 GB) are kept locally in `data/raw/` and are not
stored on GitHub because of their size; [`data/README.md`](data/README.md) describes the folder layout, and a few sample
photographs are included in `data/samples/`. Image caches and feature files are regenerated by the pipelines and are not
committed. The large training checkpoints are not
committed either (several exceed GitHub's 100 MB file limit); the web app only needs the small classifier weights in
`models/deploy/` (included) and the public DINOv2 weights (downloaded automatically).

## Licence

MIT - see [LICENSE](LICENSE).
