"""
Comprehensive Illumination Robustness Study
===========================================
Implements the full evaluation using:
1. Official compphoto/Intrinsic (Yağız Aksoy lab, TOG 2024 ColorfulShading) - extracts hr_alb
2. Official HUST-IAL/CoTF (CVPR 2024 Real-time Exposure Correction) - runs CoNet with sice_net.pth

Evaluates:
- Baseline (Raw images)
- Official HUST-IAL/CoTF Exposure Correction
- Official compphoto/Intrinsic Albedo Extraction
- Combined (Albedo + Exposure)

Breakdown:
- Full Test Set (309 images)
- 10x Dataset Subset (74 images, old_raghav continuous sequence)
- New Dataset Subset (235 images, new_raghav random captures)
- Models: ConvNeXt-Tiny (224px), EfficientNet-B3 (300px), ConvNeXt-Tiny (384px)
"""

import sys, os, time, json, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import timm
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from illumination.albedo_extractor import AlbedoExtractor
from illumination.exposure_corrector import ExposureCorrector

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES  = 3
CLASS_NAMES  = ["new", "mid", "old"]
CLASS_TO_IDX = {n: i for i, n in enumerate(CLASS_NAMES)}

PHASE1_ROOT = PROJECT_ROOT.parent / "phase1_biscuit_microstructure"
SPLITS_DIR = PHASE1_ROOT / "data" / "v2_splits"
MODELS_DIR = PHASE1_ROOT / "models" / "v2"
OUT_DIR    = PROJECT_ROOT / "results" / "illumination_robust"
CACHE_DIR  = PROJECT_ROOT / "data" / "test_illum_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_CONFIGS = {
    "convnext_tiny_224":   {"timm": "convnext_tiny", "res": 224, "pth": "convnext_tiny_224_best.pth"},
    "efficientnet_b3_300": {"timm": "efficientnet_b3", "res": 300, "pth": "efficientnet_b3_300_best.pth"},
    "convnext_tiny_384":   {"timm": "convnext_tiny", "res": 384, "pth": "convnext_tiny_384_best.pth"},
}


def precompute_test_cache(test_df):
    """
    Precomputes and caches the preprocessed test images so that
    multiple models can be evaluated in seconds.
    """
    print(f"\n{'='*70}")
    print(f"  PRECOMPUTING DEEP ILLUMINATION PREPROCESSED TEST CACHE ({len(test_df)} images)")
    print(f"{'='*70}")

    cotf_dir = CACHE_DIR / "cotf"
    alb_dir  = CACHE_DIR / "albedo"
    comb_dir = CACHE_DIR / "combined"
    for d in [cotf_dir, alb_dir, comb_dir]:
        d.mkdir(parents=True, exist_ok=True)

    ec  = ExposureCorrector(use_fallback=False)
    ext = AlbedoExtractor(use_fallback=False)

    print(f"  CoTF Deep Available:     {ec._deep_available}")
    print(f"  Intrinsic Deep Available:{ext._deep_available}")

    cache_records = []

    for idx, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Processing test images"):
        p = row["cached_filepath"] if "cached_filepath" in row and pd.notna(row["cached_filepath"]) else row["filepath"]
        img_name = Path(p).stem

        cotf_path = cotf_dir / f"{img_name}.jpg"
        alb_path  = alb_dir  / f"{img_name}.jpg"
        comb_path = comb_dir / f"{img_name}.jpg"

        with Image.open(p) as raw_img:
            img = raw_img.convert("RGB")
            # 1. CoTF
            if not cotf_path.exists():
                cotf_img = ec.correct(img)
                cotf_img.save(cotf_path, "JPEG", quality=95)

            # 2. Intrinsic Albedo
            if not alb_path.exists():
                alb_img = ext.extract(img)
                alb_img.save(alb_path, "JPEG", quality=95)

            # 3. Combined
            if not comb_path.exists():
                # Apply CoTF to albedo
                with Image.open(alb_path) as a_img:
                    comb_img = ec.correct(a_img)
                    comb_img.save(comb_path, "JPEG", quality=95)

        cache_records.append({
            "idx": idx,
            "raw": p,
            "cotf": str(cotf_path),
            "albedo": str(alb_path),
            "combined": str(comb_path),
            "source": row["source"],
            "label_class": row["label_class"],
            "day_num": row["day_num"]
        })

    cache_df = pd.DataFrame(cache_records)
    cache_df.to_csv(CACHE_DIR / "test_cache_manifest.csv", index=False)
    print("  ✓ Precomputed test cache completed and saved to:", CACHE_DIR)
    return cache_df


class CachedTestDataset(Dataset):
    def __init__(self, df, mode="raw", image_size=224, subset_source=None):
        if subset_source is not None:
            self.df = df[df["source"] == subset_source].reset_index(drop=True)
        else:
            self.df = df.copy().reset_index(drop=True)
        self.mode = mode
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
        ])

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        col = "raw" if self.mode == "baseline" else self.mode
        img_path = row[col]
        img = Image.open(img_path).convert("RGB")
        img = self.transform(img)
        label = CLASS_TO_IDX[row["label_class"]]
        return img, label


def load_model(cfg):
    model = timm.create_model(cfg["timm"], pretrained=False, num_classes=NUM_CLASSES)
    ckpt = torch.load(MODELS_DIR / cfg["pth"], map_location=DEVICE, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    else:
        state = ckpt
    model.load_state_dict(state, strict=True)
    model.eval().to(DEVICE)
    return model


@torch.no_grad()
def evaluate(model, loader):
    all_preds, all_labels = [], []
    for imgs, labels in loader:
        imgs = imgs.to(DEVICE)
        preds = model(imgs).argmax(1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())
    acc = accuracy_score(all_labels, all_preds) * 100
    report = classification_report(all_labels, all_preds,
                                   target_names=CLASS_NAMES, output_dict=True)
    cm = confusion_matrix(all_labels, all_preds)
    return acc, report, cm


def main():
    test_csv = SPLITS_DIR / "test.csv"
    test_df = pd.read_csv(test_csv)
    test_df = test_df[test_df["label_class"].isin(CLASS_NAMES)].reset_index(drop=True)

    cache_manifest = CACHE_DIR / "test_cache_manifest.csv"
    if cache_manifest.exists() and len(pd.read_csv(cache_manifest)) == len(test_df):
        print(f"Loading pre-existing cache manifest ({len(test_df)} images)...")
        cache_df = pd.read_csv(cache_manifest)
    else:
        cache_df = precompute_test_cache(test_df)

    modes = ["baseline", "cotf", "albedo", "combined"]
    subsets = [
        ("Full Test Set (309 images)", None),
        ("10x Dataset (74 images - old_raghav continuous)", "old_raghav"),
        ("New Set (235 images - new_raghav random captures)", "new_raghav"),
    ]

    all_study_results = []

    for model_key, cfg in MODEL_CONFIGS.items():
        print(f"\n{'='*70}")
        print(f"  EVALUATING MODEL: {model_key} (Resolution: {cfg['res']}px)")
        print(f"{'='*70}")
        model = load_model(cfg)

        model_res = {"model": model_key, "subsets": {}}

        for sub_name, sub_filter in subsets:
            print(f"\n  >> Subset: {sub_name}")
            sub_res = {}
            base_acc = None

            for mode in modes:
                ds = CachedTestDataset(cache_df, mode=mode, image_size=cfg["res"], subset_source=sub_filter)
                loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
                acc, report, cm = evaluate(model, loader)

                if mode == "baseline":
                    base_acc = acc
                    delta_str = " (ref)"
                else:
                    diff = acc - base_acc
                    delta_str = f" ({'+' if diff >= 0 else ''}{diff:.2f}pp)"

                sub_res[mode] = {
                    "accuracy": round(acc, 2),
                    "delta_vs_baseline": round(acc - base_acc, 2),
                    "per_class": {k: round(v["f1-score"]*100, 2) for k, v in report.items() if k in CLASS_NAMES},
                    "confusion_matrix": cm.tolist()
                }
                print(f"     [{mode:9s}]  Acc: {acc:6.2f}%{delta_str}  | F1: new={sub_res[mode]['per_class']['new']:.1f}%, mid={sub_res[mode]['per_class']['mid']:.1f}%, old={sub_res[mode]['per_class']['old']:.1f}%")

            model_res["subsets"][sub_name] = sub_res

        all_study_results.append(model_res)

    # Save comprehensive results
    out_file = OUT_DIR / "deep_illumination_study.json"
    with open(out_file, "w") as f:
        json.dump(all_study_results, f, indent=2)
    print(f"\n  ✓ Full study results saved to: {out_file}")

    # Summary table printout
    print(f"\n{'='*75}")
    print("  COMPREHENSIVE SUMMARY: DEEP ILLUMINATION TECHNIQUES ON TEST SETS")
    print(f"{'='*75}")
    for sub_name, _ in subsets:
        print(f"\n  >>> {sub_name} <<<")
        print(f"  {'Model':<22} {'Baseline':>10} {'CoTF (CVPR24)':>15} {'Intrinsic (TOG24)':>18} {'Combined':>12}")
        print("  " + "-"*71)
        for r in all_study_results:
            m = r["subsets"][sub_name]
            print(f"  {r['model']:<22} {m['baseline']['accuracy']:>9.2f}% {m['cotf']['accuracy']:>14.2f}% {m['albedo']['accuracy']:>17.2f}% {m['combined']['accuracy']:>11.2f}%")


if __name__ == "__main__":
    main()
