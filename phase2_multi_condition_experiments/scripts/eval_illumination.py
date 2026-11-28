"""
Illumination Preprocessing Evaluation
======================================
Tests existing trained models (convnext_tiny, convnext_tiny_384, efficientnet_b3)
on the 10x dataset with three preprocessing modes:
  - baseline   (no preprocessing)
  - albedo     (CLAHE on LAB L-channel)
  - exposure   (adaptive gamma + CLAHE)
  - combined   (albedo then exposure)

Outputs a comparison table + saves results/illumination_robust/inference_comparison.json
"""
import sys, json, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import timm
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from illumination.albedo_extractor import AlbedoTransform
from illumination.exposure_corrector import ExposureCorrectionTransform

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES  = 3
CLASS_NAMES  = ["new", "mid", "old"]
CLASS_TO_IDX = {n: i for i, n in enumerate(CLASS_NAMES)}

PHASE1_ROOT = PROJECT_ROOT.parent / "phase1_biscuit_microstructure"
SPLITS_DIR  = PHASE1_ROOT / "data" / "v2_splits"
MODELS_DIR  = PHASE1_ROOT / "models" / "v2"
OUT_DIR     = PROJECT_ROOT / "results" / "illumination_robust"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_CONFIGS = {
    "convnext_tiny_224":   {"timm": "convnext_tiny",   "res": 224, "pth": "convnext_tiny_224_best.pth"},
    "efficientnet_b3_300": {"timm": "efficientnet_b3", "res": 300, "pth": "efficientnet_b3_300_best.pth"},
    "convnext_tiny_384":   {"timm": "convnext_tiny",   "res": 384, "pth": "convnext_tiny_384_best.pth"},
}

MODES = ["baseline", "albedo", "exposure", "combined"]

# Previous 10x closed-set test accuracies (from results/v2/*/results.json)
PREVIOUS = {
    "convnext_tiny_224":   92.56,
    "efficientnet_b3_300": 88.03,
    "convnext_tiny_384":   89.97,
}


class TestDataset(Dataset):
    def __init__(self, csv_path, transform):
        self.df = pd.read_csv(csv_path)
        self.df = self.df[self.df["label_class"].isin(CLASS_NAMES)].reset_index(drop=True)
        self.transform = transform

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        p = (row["cached_filepath"]
             if "cached_filepath" in row and pd.notna(row.get("cached_filepath"))
             else row["filepath"])
        img = Image.open(p).convert("RGB")
        if self.transform: img = self.transform(img)
        return img, CLASS_TO_IDX[row["label_class"]]


def build_transform(mode: str, image_size: int):
    norm = transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    illum = []
    if mode in ("albedo", "combined"):
        illum.append(AlbedoTransform(use_fallback=False))
    if mode in ("exposure", "combined"):
        illum.append(ExposureCorrectionTransform(use_fallback=False))
    # Resize FIRST so CLAHE/gamma runs on the small model-input image,
    # not on the original full-resolution phone photo. Much faster.
    return transforms.Compose(
        [transforms.Resize((image_size, image_size))]
        + illum
        + [transforms.ToTensor(), norm]
    )


def load_model(cfg):
    model = timm.create_model(cfg["timm"], pretrained=False, num_classes=NUM_CLASSES)
    ckpt  = torch.load(MODELS_DIR / cfg["pth"], map_location=DEVICE, weights_only=False)
    # Checkpoint may be a plain state_dict or a dict wrapping it
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict) and any(k.startswith("stem") or k.startswith("stages") or k.startswith("features") for k in ckpt):
        state = ckpt          # already a raw state dict
    else:
        # Try to find the state dict inside whatever key is there
        state = next((v for v in ckpt.values() if isinstance(v, dict) and len(v) > 10), ckpt)
    model.load_state_dict(state, strict=True)
    model.eval().to(DEVICE)
    return model


@torch.no_grad()
def evaluate_model(model, loader):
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
    print(f"\n{'='*72}")
    print("  ILLUMINATION PREPROCESSING — INFERENCE EVALUATION ON 10x DATASET")
    print(f"{'='*72}")
    print(f"  Device: {DEVICE}")
    print(f"  Test set: {SPLITS_DIR}/test.csv")

    test_csv = SPLITS_DIR / "test.csv"
    if not test_csv.exists():
        print("ERROR: test.csv not found."); return

    all_results = []

    for model_key, cfg in MODEL_CONFIGS.items():
        print(f"\n  ── Model: {model_key} ──")
        pth = MODELS_DIR / cfg["pth"]
        if not pth.exists():
            print(f"  SKIP — weights not found: {pth}"); continue

        model = load_model(cfg)
        model_results = {"model": model_key, "modes": {}}

        for mode in MODES:
            tf = build_transform(mode, cfg["res"])
            ds = TestDataset(test_csv, tf)
            loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)

            acc, report, cm = evaluate_model(model, loader)
            prev = PREVIOUS[model_key]
            delta = acc - prev

            model_results["modes"][mode] = {
                "test_accuracy": round(acc, 2),
                "baseline_prev": prev,
                "delta_vs_prev": round(delta, 2),
                "per_class_f1": {k: round(v["f1-score"]*100, 2)
                                 for k, v in report.items() if k in CLASS_NAMES},
                "confusion_matrix": cm.tolist(),
            }
            sign = "+" if delta >= 0 else ""
            print(f"    [{mode:9s}]  acc={acc:.2f}%  (prev={prev:.2f}%  delta={sign}{delta:.2f}pp)")

        all_results.append(model_results)

    # ── Summary table ───────────────────────────────────────────────────────
    print(f"\n{'='*72}")
    print("  SUMMARY — Test Accuracy on 10x Dataset")
    print(f"{'='*72}")
    hdr = f"  {'Model':<24} {'Baseline':>10} {'Albedo':>10} {'Exposure':>10} {'Combined':>10}"
    print(hdr)
    print("  " + "-"*68)
    for r in all_results:
        m = r["modes"]
        row = (f"  {r['model']:<24}"
               f" {m['baseline']['test_accuracy']:>9.2f}%"
               f" {m['albedo']['test_accuracy']:>9.2f}%"
               f" {m['exposure']['test_accuracy']:>9.2f}%"
               f" {m['combined']['test_accuracy']:>9.2f}%")
        print(row)

    print(f"\n  Deltas vs previous 10x results:")
    hdr2 = f"  {'Model':<24} {'Δ Baseline':>12} {'Δ Albedo':>12} {'Δ Exposure':>12} {'Δ Combined':>12}"
    print(hdr2)
    print("  " + "-"*74)
    for r in all_results:
        m = r["modes"]
        def fmt(d):
            v = d["delta_vs_prev"]
            return f"{'+'if v>=0 else ''}{v:.2f}pp"
        row = (f"  {r['model']:<24}"
               f" {fmt(m['baseline']):>12}"
               f" {fmt(m['albedo']):>12}"
               f" {fmt(m['exposure']):>12}"
               f" {fmt(m['combined']):>12}")
        print(row)

    # ── Save ────────────────────────────────────────────────────────────────
    out_path = OUT_DIR / "inference_comparison.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Results saved → {out_path}")
    return all_results


if __name__ == "__main__":
    main()
