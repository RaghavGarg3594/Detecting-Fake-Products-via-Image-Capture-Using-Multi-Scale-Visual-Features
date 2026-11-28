"""
Illumination-Robust Training Script
=====================================
Implements the two illumination-correction strategies suggested by Prof. Sumit:

  [1] Albedo pre-processing  (compphoto/Intrinsic — ColorfulShading)
      https://yaksoy.github.io/ColorfulShading/
      → Extract the albedo (reflectance) layer from every image to remove
        shading/illumination information before training and inference.

  [2] Exposure correction    (HUST-IAL/CoTF — CVPR 2024)
      https://github.com/HUST-IAL/CoTF
      → Correct under- or over-exposure before training and inference to
        bring all images into a "normal" exposure range.

Three training modes are supported:
  --mode baseline   : standard pipeline (no illumination preprocessing)
  --mode albedo     : [1] albedo pre-processing
  --mode exposure   : [2] exposure correction
  --mode combined   : albedo then exposure correction (sequential)

Usage examples:
  python src/models/train_illumination_robust.py --mode baseline
  python src/models/train_illumination_robust.py --mode albedo --model convnext_tiny
  python src/models/train_illumination_robust.py --mode exposure --model convnext_tiny
  python src/models/train_illumination_robust.py --mode combined --model convnext_tiny
  python src/models/train_illumination_robust.py --mode all   # run all four

The script re-uses all training infrastructure (augmentation, Mixup/CutMix,
cosine LR, early stopping) from train_v2.py and only swaps in the
illumination-preprocessing transforms.
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
import copy
import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import timm
from timm.data.mixup import Mixup
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tqdm import tqdm

# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PHASE1_ROOT  = PROJECT_ROOT.parent / "phase1_biscuit_microstructure"
SPLITS_DIR   = PHASE1_ROOT / "data" / "v2_splits"
RESULTS_DIR  = PROJECT_ROOT / "results" / "illumination_robust"
MODELS_DIR   = PROJECT_ROOT / "models"  / "illumination_robust"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# ── Illumination modules ───────────────────────────────────────────────────────
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from illumination.albedo_extractor import AlbedoTransform
from illumination.exposure_corrector import ExposureCorrectionTransform

# ── Setup ──────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES  = 3
CLASS_NAMES  = ["new", "mid", "old"]
CLASS_TO_IDX = {n: i for i, n in enumerate(CLASS_NAMES)}

DEFAULT_HP = {
    "batch_size":    16,
    "max_epochs":    35,
    "lr":            2e-4,
    "weight_decay":  1e-2,
    "label_smoothing": 0.1,
    "warmup_epochs": 3,
    "patience":      8,
    "freeze_epochs": 3,
    "mixup_alpha":   0.2,
    "cutmix_alpha":  1.0,
    "mixup_prob":    0.5,
    "num_workers":   0,       # Windows compatibility
}


# ══════════════════════════════════════════════════════════════════════════════
# Transform builders
# ══════════════════════════════════════════════════════════════════════════════

def build_transforms(mode: str, image_size: int = 224):
    """
    Build train / val transform pairs for the given illumination mode.

    mode: "baseline" | "albedo" | "exposure" | "combined"

    The illumination preprocessing transform is ALWAYS placed first (before
    any spatial augmentation or normalisation) so that:
      - Training: the model learns from albedo/exposure-corrected images.
      - Inference: the same preprocessing is applied, ensuring train/test consistency.
    """
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225])

    # ── illumination pre-step ─────────────────────────────────────────────
    illum_steps = []
    if mode in ("albedo", "combined"):
        illum_steps.append(AlbedoTransform(use_fallback=False))
        print(f"  [Transform] Albedo extraction enabled")
    if mode in ("exposure", "combined"):
        illum_steps.append(ExposureCorrectionTransform(use_fallback=False))
        print(f"  [Transform] Exposure correction enabled")
    if mode == "baseline":
        print(f"  [Transform] Baseline — no illumination preprocessing")

    # ── Train augmentation (heavy, same as train_v2.py) ───────────────────
    train_tf = transforms.Compose(
        illum_steps + [
            transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0), ratio=(0.8, 1.2)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(30),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1),
                                    scale=(0.9, 1.1), shear=10),
            transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
            transforms.ColorJitter(brightness=0.3, contrast=0.3,
                                   saturation=0.3, hue=0.1),
            transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0)),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            norm,
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
        ]
    )

    # ── Val / test transform (minimal — only illumination + resize + norm) ─
    val_tf = transforms.Compose(
        illum_steps + [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            norm,
        ]
    )

    return train_tf, val_tf


# ══════════════════════════════════════════════════════════════════════════════
# Dataset
# ══════════════════════════════════════════════════════════════════════════════

class IlluminationDataset(Dataset):
    """Dataset that reads from the same CSV splits as train_v2.py."""

    def __init__(self, csv_path: Path, transform=None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform
        valid = self.df["label_class"].isin(CLASS_NAMES)
        if not valid.all():
            self.df = self.df[valid].reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = (row["cached_filepath"]
                    if "cached_filepath" in row and pd.notna(row["cached_filepath"])
                    else row["filepath"])
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = CLASS_TO_IDX[row["label_class"]]
        return img, label


# ══════════════════════════════════════════════════════════════════════════════
# Training engine  (mirrors train_v2.py logic)
# ══════════════════════════════════════════════════════════════════════════════

def train_one_epoch(model, loader, criterion, optimizer, mixup_fn=None, epoch=0):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    pbar = tqdm(loader, desc=f"  Epoch {epoch+1} [Train]", leave=False)
    for images, labels in pbar:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        if mixup_fn is not None:
            images, labels_m = mixup_fn(images, labels)
            out = model(images); loss = criterion(out, labels_m)
            total += labels.size(0)
        else:
            out = model(images); loss = criterion(out, labels)
            _, pred = out.max(1)
            correct += pred.eq(labels).sum().item()
            total += labels.size(0)
        loss.backward(); optimizer.step()
        total_loss += loss.item()
    acc = correct / max(total, 1)
    return total_loss / len(loader), acc


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        out = model(images)
        loss = criterion(out, labels)
        _, pred = out.max(1)
        correct += pred.eq(labels).sum().item()
        total += labels.size(0)
        total_loss += loss.item()
        all_preds.extend(pred.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    acc = correct / total
    return total_loss / len(loader), acc, all_preds, all_labels


# ══════════════════════════════════════════════════════════════════════════════
# Main experiment runner
# ══════════════════════════════════════════════════════════════════════════════

def run_experiment(mode: str, model_name: str = "convnext_tiny", image_size: int = 224):
    """
    Train a single model with the given illumination preprocessing mode.
    Returns a results dict.
    """
    hp = DEFAULT_HP.copy()
    exp_name = f"{model_name}_{mode}_{image_size}px"
    exp_dir  = RESULTS_DIR / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  EXPERIMENT: {exp_name}")
    print(f"  Mode: {mode}  |  Model: {model_name}  |  Res: {image_size}px")
    print(f"  Device: {DEVICE}")
    print(f"{'='*60}")

    # ── Transforms ────────────────────────────────────────────────────────
    train_tf, val_tf = build_transforms(mode, image_size)

    # ── Datasets & loaders ────────────────────────────────────────────────
    train_ds = IlluminationDataset(SPLITS_DIR / "train.csv", transform=train_tf)
    val_ds   = IlluminationDataset(SPLITS_DIR / "val.csv",   transform=val_tf)
    test_ds  = IlluminationDataset(SPLITS_DIR / "test.csv",  transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=hp["batch_size"],
                              shuffle=True,  num_workers=hp["num_workers"], pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=hp["batch_size"],
                              shuffle=False, num_workers=hp["num_workers"], pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=hp["batch_size"],
                              shuffle=False, num_workers=hp["num_workers"], pin_memory=True)

    print(f"  Train: {len(train_ds)}  Val: {len(val_ds)}  Test: {len(test_ds)}")

    # ── Model ─────────────────────────────────────────────────────────────
    model_cfg = {
        "convnext_tiny": "convnext_tiny",
        "efficientnet_b3": "efficientnet_b3",
        "resnet50": "resnet50",
    }
    timm_name = model_cfg.get(model_name, model_name)
    model = timm.create_model(timm_name, pretrained=True,
                              num_classes=NUM_CLASSES).to(DEVICE)

    # ── Loss & optimiser ──────────────────────────────────────────────────
    criterion = nn.CrossEntropyLoss(label_smoothing=hp["label_smoothing"])
    optimizer = optim.AdamW(model.parameters(), lr=hp["lr"],
                            weight_decay=hp["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=hp["max_epochs"] - hp["warmup_epochs"], eta_min=1e-6
    )

    # Mixup / CutMix
    mixup_fn = Mixup(
        mixup_alpha=hp["mixup_alpha"], cutmix_alpha=hp["cutmix_alpha"],
        prob=hp["mixup_prob"], num_classes=NUM_CLASSES
    )

    # ── Warmup helper ─────────────────────────────────────────────────────
    def warmup_lr(epoch):
        if epoch < hp["warmup_epochs"]:
            return (epoch + 1) / hp["warmup_epochs"]
        return 1.0

    warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_lr)

    # ── Gradual unfreezing: freeze backbone for first freeze_epochs ───────
    for name, param in model.named_parameters():
        if not any(h in name for h in ["head", "fc", "classifier"]):
            param.requires_grad = False
    print(f"  Backbone frozen for {hp['freeze_epochs']} epochs.")

    # ── Training loop ─────────────────────────────────────────────────────
    best_val_acc = 0.0
    best_state   = None
    history      = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    patience_ctr = 0

    for epoch in range(hp["max_epochs"]):
        # Unfreeze backbone after freeze_epochs
        if epoch == hp["freeze_epochs"]:
            for param in model.parameters():
                param.requires_grad = True
            print(f"  Backbone unfrozen at epoch {epoch+1}.")

        use_mixup = epoch >= hp["freeze_epochs"]
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer,
            mixup_fn=(mixup_fn if use_mixup else None), epoch=epoch
        )
        vl_loss, vl_acc, _, _ = evaluate(model, val_loader, criterion)

        # LR schedule
        if epoch < hp["warmup_epochs"]:
            warmup_scheduler.step()
        else:
            scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(vl_acc)

        print(f"  Ep {epoch+1:2d}  train_acc={tr_acc:.4f}  val_acc={vl_acc:.4f}  "
              f"lr={optimizer.param_groups[0]['lr']:.2e}")

        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            best_state = copy.deepcopy(model.state_dict())
            patience_ctr = 0
            torch.save(best_state, MODELS_DIR / f"{exp_name}_best.pth")
        else:
            patience_ctr += 1
            if patience_ctr >= hp["patience"]:
                print(f"  Early stopping at epoch {epoch+1} (patience={hp['patience']})")
                break

    # ── Test evaluation ───────────────────────────────────────────────────
    model.load_state_dict(best_state)
    _, test_acc, preds, labels_true = evaluate(model, test_loader, criterion)
    report = classification_report(labels_true, preds,
                                   target_names=CLASS_NAMES, output_dict=True)
    cm = confusion_matrix(labels_true, preds)

    print(f"\n  ✓ Test accuracy ({mode}): {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"    Best val acc:            {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")

    # ── Plots ─────────────────────────────────────────────────────────────
    _save_training_plots(history, cm, exp_dir, exp_name)

    # ── Results dict ──────────────────────────────────────────────────────
    result = {
        "experiment":    exp_name,
        "mode":          mode,
        "model":         model_name,
        "image_size":    image_size,
        "test_accuracy": round(test_acc * 100, 2),
        "best_val_acc":  round(best_val_acc * 100, 2),
        "per_class":     {k: round(v["f1-score"] * 100, 2)
                          for k, v in report.items() if k in CLASS_NAMES},
        "confusion_matrix": cm.tolist(),
        "timestamp":     datetime.now().isoformat(),
    }
    with open(exp_dir / "results.json", "w") as f:
        json.dump(result, f, indent=2)

    return result


def _save_training_plots(history, cm, out_dir, name):
    """Save loss/accuracy curves and confusion matrix."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss
    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"],   label="Val")
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend()

    # Accuracy
    axes[1].plot(epochs, history["train_acc"], label="Train")
    axes[1].plot(epochs, history["val_acc"],   label="Val")
    axes[1].set_title("Accuracy"); axes[1].set_xlabel("Epoch"); axes[1].legend()

    # Confusion matrix
    im = axes[2].imshow(cm, cmap="Blues")
    axes[2].set_xticks(range(NUM_CLASSES)); axes[2].set_xticklabels(CLASS_NAMES)
    axes[2].set_yticks(range(NUM_CLASSES)); axes[2].set_yticklabels(CLASS_NAMES)
    axes[2].set_title("Confusion Matrix (Test)")
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            axes[2].text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=11)
    plt.colorbar(im, ax=axes[2])

    plt.suptitle(name, fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "training_summary.png", dpi=150, bbox_inches="tight")
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Comparison report
# ══════════════════════════════════════════════════════════════════════════════

def print_comparison(results: list):
    print(f"\n{'='*70}")
    print(f"  ILLUMINATION ROBUSTNESS — EXPERIMENT SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Mode':<12}  {'Model':<18}  {'Test Acc':>10}  {'Best Val':>10}")
    print(f"  {'-'*58}")
    baseline_acc = None
    for r in results:
        acc = r["test_accuracy"]
        val = r["best_val_acc"]
        delta = ""
        if r["mode"] == "baseline":
            baseline_acc = acc
        elif baseline_acc is not None:
            diff = acc - baseline_acc
            delta = f"  ({'+' if diff >= 0 else ''}{diff:.2f}pp vs baseline)"
        print(f"  {r['mode']:<12}  {r['model']:<18}  {acc:>9.2f}%  {val:>9.2f}%{delta}")
    print(f"{'='*70}\n")

    # Save combined summary
    summary_path = RESULTS_DIR / "illumination_comparison.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Full results saved to: {summary_path}")


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Illumination-robust biscuit recognition training."
    )
    parser.add_argument(
        "--mode", default="all",
        choices=["baseline", "albedo", "exposure", "combined", "all"],
        help="Illumination preprocessing mode (default: all — runs all four)."
    )
    parser.add_argument(
        "--model", default="convnext_tiny",
        choices=["convnext_tiny", "efficientnet_b3", "resnet50"],
        help="Backbone model (default: convnext_tiny — best performer)."
    )
    parser.add_argument(
        "--res", type=int, default=224,
        help="Input resolution (default: 224)."
    )
    args = parser.parse_args()

    modes = ["baseline", "albedo", "exposure", "combined"] if args.mode == "all" else [args.mode]

    print(f"\n  Running illumination robustness experiments")
    print(f"  Modes: {modes}")
    print(f"  Model: {args.model}  |  Resolution: {args.res}px")
    print(f"  Device: {DEVICE}")

    # Check that split CSVs exist
    for split in ["train.csv", "val.csv", "test.csv"]:
        if not (SPLITS_DIR / split).exists():
            print(f"\n  ERROR: {SPLITS_DIR / split} not found.")
            print("  Run 'python src/models/train_v2.py' first to generate splits.")
            sys.exit(1)

    results = []
    for mode in modes:
        r = run_experiment(mode, model_name=args.model, image_size=args.res)
        results.append(r)

    print_comparison(results)


if __name__ == "__main__":
    main()
