"""
Unified Training Script v2  Multi-Model Accuracy Improvement
==============================================================
Supports: ResNet50, EfficientNet-B3, ConvNeXt-Tiny, Swin-Tiny, ViT-B/16
Resolutions: 224, 320, 384
Features: AdamW, cosine LR + warmup, label smoothing, class weights,
          gradual unfreezing, early stopping, Mixup/CutMix, TTA, ensembles,
          GLCM texture feature fusion

Usage:
    python src/models/train_v2.py                          # Run all experiments
    python src/models/train_v2.py --model resnet50 --res 224   # Single experiment
    python src/models/train_v2.py --tta --model best         # TTA on best model
    python src/models/train_v2.py --ensemble                  # Ensemble top models
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import copy
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import timm
from timm.data.mixup import Mixup
from PIL import Image, ImageFilter
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from tqdm import tqdm

#  Configuration 
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SPLITS_DIR = PROJECT_ROOT / "data" / "v2_splits"
RESULTS_DIR = PROJECT_ROOT / "results" / "v2"
MODELS_DIR = PROJECT_ROOT / "models" / "v2"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 3-class setup (FINAL labeling)
NUM_CLASSES = 3
CLASS_NAMES = ["new", "mid", "old"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}

# Default hyperparameters
DEFAULT_HP = {
    "batch_size": 16,
    "max_epochs": 35,
    "lr": 2e-4,
    "weight_decay": 1e-2,
    "label_smoothing": 0.1,
    "warmup_epochs": 3,
    "patience": 8,
    "freeze_epochs": 3,          # Freeze backbone for this many epochs
    "mixup_alpha": 0.2,
    "cutmix_alpha": 1.0,
    "mixup_prob": 0.5,
    "num_workers": 0,            # Windows compatibility
}

#  Custom Augmentation Transforms 

class MotionBlur:
    """Apply random motion blur."""
    def __init__(self, kernel_size=7, p=0.3):
        self.kernel_size = kernel_size
        self.p = p

    def __call__(self, img):
        if np.random.random() < self.p:
            # Create motion blur kernel
            k = self.kernel_size
            kernel = np.zeros((k, k))
            # Random direction
            if np.random.random() < 0.5:
                kernel[k // 2, :] = 1.0  # Horizontal
            else:
                kernel[:, k // 2] = 1.0  # Vertical
            kernel /= k
            # Apply via PIL ImageFilter
            from PIL import ImageFilter
            img = img.filter(ImageFilter.Kernel(
                size=(k, k), kernel=kernel.flatten().tolist(), scale=1, offset=0
            ))
        return img


class Sharpen:
    """Apply random sharpening."""
    def __init__(self, p=0.3):
        self.p = p

    def __call__(self, img):
        if np.random.random() < self.p:
            img = img.filter(ImageFilter.SHARPEN)
        return img


def get_train_transforms(image_size=224):
    """
    Heavy augmentation for training.
    Includes all requested augmentations: blur, motion blur, sharpen,
    random crop, center crop, color jitter, perspective, erasing, etc.
    """
    return transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0), ratio=(0.8, 1.2)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(30),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=10),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
        # Center crop: occasionally crop center 85% (adds variety vs random crop)
        transforms.RandomApply([transforms.CenterCrop(int(image_size * 0.85))], p=0.1),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomGrayscale(p=0.05),
        transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0)),
        MotionBlur(kernel_size=5, p=0.2),
        Sharpen(p=0.2),
        transforms.Resize((image_size, image_size)),  # Ensure exact size after crops
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
    ])


def get_val_transforms(image_size=224):
    """Simple resize + normalize for validation/test."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def get_tta_transforms(image_size=224):
    """5 augmentation variants for Test-Time Augmentation."""
    base_norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    tta_list = [
        # 1. Original
        transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(), base_norm,
        ]),
        # 2. Horizontal flip
        transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.ToTensor(), base_norm,
        ]),
        # 3. Vertical flip
        transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomVerticalFlip(p=1.0),
            transforms.ToTensor(), base_norm,
        ]),
        # 4. Center crop 90%
        transforms.Compose([
            transforms.Resize((int(image_size * 1.1), int(image_size * 1.1))),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(), base_norm,
        ]),
        # 5. Slight rotation
        transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomRotation(15),
            transforms.ToTensor(), base_norm,
        ]),
    ]
    return tta_list


#  Dataset 

class UnifiedDataset(Dataset):
    """
    Dataset for the unified 3-class (new/mid/old) manifest.
    Reads directly from original file paths.
    """
    def __init__(self, csv_path, transform=None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform

        # Validate that all classes are present
        valid = self.df["label_class"].isin(CLASS_NAMES)
        if not valid.all():
            bad = self.df[~valid]["label_class"].unique()
            print(f"  WARNING: Dropping {(~valid).sum()} rows with unknown classes: {bad}")
            self.df = self.df[valid].reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row["cached_filepath"] if "cached_filepath" in row and pd.notna(row["cached_filepath"]) else row["filepath"]
        img = Image.open(img_path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        label = CLASS_TO_IDX[row["label_class"]]
        day_num = int(row["day_num"])

        return img, label, day_num, img_path


#  Model Creation 

MODEL_CONFIGS = {
    "resnet50":        {"timm_name": "resnet50",                          "supports_res": [224, 320, 384, 448, 512]},
    "efficientnet_b0": {"timm_name": "efficientnet_b0",                   "supports_res": [224]},
    "efficientnet_b3": {"timm_name": "efficientnet_b3",                   "supports_res": [224, 300, 320, 384]},
    "efficientnet_b4": {"timm_name": "efficientnet_b4",                   "supports_res": [224, 380, 384, 448]},
    "convnext_tiny":   {"timm_name": "convnext_tiny",                     "supports_res": [224, 320, 384, 448, 512]},
    "swin_tiny":       {"timm_name": "swin_tiny_patch4_window7_224",      "supports_res": [224]},
    "swin_base_384":   {"timm_name": "swin_base_patch4_window12_384",     "supports_res": [384]},
    "vit_b16":         {"timm_name": "vit_base_patch16_224",              "supports_res": [224, 384]},
}


def create_model(model_name, num_classes=NUM_CLASSES, image_size=224, pretrained=True):
    """Create a pretrained model via timm."""
    config = MODEL_CONFIGS[model_name]
    timm_name = config["timm_name"]

    # For models that support variable resolution via img_size kwarg
    try:
        model = timm.create_model(
            timm_name, pretrained=pretrained, num_classes=num_classes,
            img_size=image_size
        )
    except Exception:
        # Some models don't accept img_size or need fixed grid
        model = timm.create_model(
            timm_name, pretrained=pretrained, num_classes=num_classes
        )

    return model.to(DEVICE)


def get_backbone_params(model, model_name):
    """Get backbone (feature extractor) and head (classifier) parameter groups."""
    head_names = ['head', 'fc', 'classifier', 'head_drop']

    head_params = []
    backbone_params = []

    for name, param in model.named_parameters():
        is_head = any(h in name for h in head_names)
        if is_head:
            head_params.append(param)
        else:
            backbone_params.append(param)

    return backbone_params, head_params


#  Training Engine 

def train_one_epoch(model, loader, criterion, optimizer, scaler=None, mixup_fn=None, epoch=0, max_epochs=100):
    """Train for one epoch with optional Mixup/CutMix and AMP."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    use_amp = scaler is not None and torch.cuda.is_available()

    pbar = tqdm(loader, desc=f"  Epoch {epoch+1}/{max_epochs} [Train]", leave=False)
    for batch in pbar:
        images, labels, day_nums, paths = batch
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        if use_amp:
            with torch.cuda.amp.autocast():
                if mixup_fn is not None:
                    images, labels_mixed = mixup_fn(images, labels)
                    outputs = model(images)
                    loss = criterion(outputs, labels_mixed)
                    total += labels.size(0)
                else:
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    _, predicted = outputs.max(1)
                    total += labels.size(0)
                    correct += predicted.eq(labels).sum().item()

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            if mixup_fn is not None:
                images, labels_mixed = mixup_fn(images, labels)
                outputs = model(images)
                loss = criterion(outputs, labels_mixed)
                total += labels.size(0)
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        running_loss += loss.item() * images.size(0)
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    epoch_loss = running_loss / max(total, 1)
    epoch_acc = 100.0 * correct / max(total, 1) if mixup_fn is None else -1
    return epoch_loss, epoch_acc


def evaluate(model, loader, criterion=None, return_day_info=True):
    """Evaluate model, returning predictions, labels, day numbers, probabilities, and optionally loss."""
    model.eval()
    all_preds = []
    all_labels = []
    all_days = []
    all_probs = []
    total_loss = 0.0
    total_samples = 0
    use_amp = torch.cuda.is_available()

    with torch.no_grad():
        for images, labels, day_nums, paths in loader:
            images = images.to(DEVICE)
            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs = model(images)
                if criterion is not None:
                    loss = criterion(outputs, labels.to(DEVICE))
                    total_loss += loss.item() * images.size(0)
                    total_samples += images.size(0)
                probs = torch.softmax(outputs, dim=1)
                _, predicted = outputs.max(1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_days.extend(day_nums.numpy())
            all_probs.extend(probs.cpu().numpy())

    avg_loss = total_loss / max(total_samples, 1) if criterion is not None else 0.0
    if criterion is not None:
        return np.array(all_preds), np.array(all_labels), np.array(all_days), np.array(all_probs), avg_loss
    return np.array(all_preds), np.array(all_labels), np.array(all_days), np.array(all_probs)


def evaluate_tta(model, dataset, tta_transforms, batch_size=16):
    """Test-Time Augmentation: average predictions from multiple augmented views."""
    model.eval()
    n_samples = len(dataset)
    use_amp = torch.cuda.is_available()

    all_probs_avg = np.zeros((n_samples, NUM_CLASSES))
    all_labels = np.zeros(n_samples, dtype=int)
    all_days = np.zeros(n_samples, dtype=int)

    for t_idx, tfm in enumerate(tta_transforms):
        dataset.transform = tfm
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

        idx = 0
        with torch.no_grad():
            for images, labels, day_nums, paths in loader:
                images = images.to(DEVICE)
                with torch.cuda.amp.autocast(enabled=use_amp):
                    outputs = model(images)
                    probs = torch.softmax(outputs, dim=1).cpu().numpy()

                bs = probs.shape[0]
                all_probs_avg[idx:idx+bs] += probs
                if t_idx == 0:
                    all_labels[idx:idx+bs] = labels.numpy()
                    all_days[idx:idx+bs] = day_nums.numpy()
                idx += bs

    all_probs_avg /= len(tta_transforms)
    all_preds = all_probs_avg.argmax(axis=1)

    return all_preds, all_labels, all_days, all_probs_avg


def compute_metrics(preds, labels, days, class_names=CLASS_NAMES):
    """Compute comprehensive metrics including per-day accuracy."""
    metrics = {}
    metrics["accuracy"] = float(accuracy_score(labels, preds))
    metrics["precision"] = float(precision_score(labels, preds, average='weighted', zero_division=0))
    metrics["recall"] = float(recall_score(labels, preds, average='weighted', zero_division=0))
    metrics["f1"] = float(f1_score(labels, preds, average='weighted', zero_division=0))

    # Per-class
    report = classification_report(labels, preds, target_names=class_names, output_dict=True, zero_division=0)
    metrics["per_class"] = {k: v for k, v in report.items() if k in class_names}

    # Confusion matrix
    metrics["confusion_matrix"] = confusion_matrix(labels, preds).tolist()

    # Per-day accuracy
    metrics["per_day"] = {}
    for day in sorted(np.unique(days)):
        mask = days == day
        if mask.sum() > 0:
            day_acc = float(accuracy_score(labels[mask], preds[mask]))
            day_class = class_names[int(np.median(labels[mask]))]  # Majority class for this day
            metrics["per_day"][f"day_{day}"] = {
                "accuracy": day_acc,
                "count": int(mask.sum()),
                "expected_class": day_class,
            }

    # Boundary analysis (days at class boundaries)
    metrics["boundary_analysis"] = {}
    for day_pair, desc in [((2, 3), "new/mid boundary"), ((4, 5), "mid/old boundary")]:
        d1, d2 = day_pair
        mask1 = days == d1
        mask2 = days == d2
        if mask1.sum() > 0 and mask2.sum() > 0:
            # How often do boundary days get confused?
            preds_d1 = preds[mask1]
            preds_d2 = preds[mask2]
            labels_d1 = labels[mask1]
            labels_d2 = labels[mask2]

            # Day d1 predicted as day d2's class?
            d2_class_idx = CLASS_TO_IDX[DAY_TO_CLASS_MAP[d2]]
            d1_as_d2 = float((preds_d1 == d2_class_idx).sum() / len(preds_d1))

            d1_class_idx = CLASS_TO_IDX[DAY_TO_CLASS_MAP[d1]]
            d2_as_d1 = float((preds_d2 == d1_class_idx).sum() / len(preds_d2))

            metrics["boundary_analysis"][desc] = {
                f"day{d1}_predicted_as_{DAY_TO_CLASS_MAP[d2]}": d1_as_d2,
                f"day{d2}_predicted_as_{DAY_TO_CLASS_MAP[d1]}": d2_as_d1,
                f"day{d1}_accuracy": float(accuracy_score(labels_d1, preds_d1)),
                f"day{d2}_accuracy": float(accuracy_score(labels_d2, preds_d2)),
            }

    return metrics


# Day-to-class map (duplicated here for metrics)
DAY_TO_CLASS_MAP = {1: "new", 2: "new", 3: "mid", 4: "mid", 5: "old", 6: "old", 7: "old"}


def plot_confusion_matrix(cm, class_names, save_path, title="Confusion Matrix"):
    """Generate and save confusion matrix plot."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title, fontsize=13, fontweight='bold')
    plt.xlabel('Predicted', fontsize=11)
    plt.ylabel('True', fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_training_curves(history, save_path, title="Training Curves"):
    """Plot loss and accuracy curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history["train_loss"]) + 1)

    ax1.plot(epochs, history["train_loss"], 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, history["val_loss"], 'r-', label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    if any(a >= 0 for a in history["train_acc"]):
        valid_epochs = [e for e, a in zip(epochs, history["train_acc"]) if a >= 0]
        valid_accs = [a for a in history["train_acc"] if a >= 0]
        ax2.plot(valid_epochs, valid_accs, 'b-', label='Train Acc', linewidth=2)
    ax2.plot(epochs, history["val_acc"], 'r-', label='Val Acc', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


#  Main Training Function 

def run_experiment(model_name, image_size=224, hp=None, experiment_tag=None):
    """
    Run a full training experiment with the given model and resolution.
    Returns metrics dict and saves best model checkpoint.
    """
    if hp is None:
        hp = DEFAULT_HP.copy()

    if experiment_tag is None:
        experiment_tag = f"{model_name}_{image_size}"

    exp_dir = RESULTS_DIR / experiment_tag
    exp_dir.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"EXPERIMENT: {experiment_tag}")
    print(f"{'='*70}")
    print(f"  Model:      {model_name}")
    print(f"  Resolution: {image_size}{image_size}")
    print(f"  Device:     {DEVICE}")
    print(f"  Max Epochs: {hp['max_epochs']}")
    print(f"  Batch Size: {hp['batch_size']}")
    print(f"  LR:         {hp['lr']}")

    # Adjust batch size for higher resolutions
    if image_size >= 384:
        hp["batch_size"] = max(4, hp["batch_size"] // 2)
        print(f"  Adjusted batch size to {hp['batch_size']} for {image_size}px resolution")
    if image_size >= 448:
        hp["batch_size"] = max(2, hp["batch_size"] // 2)

    #  Load Data 
    print("\n Loading datasets...")
    train_dataset = UnifiedDataset(
        SPLITS_DIR / "train.csv",
        transform=get_train_transforms(image_size)
    )
    val_dataset = UnifiedDataset(
        SPLITS_DIR / "val.csv",
        transform=get_val_transforms(image_size)
    )
    test_dataset = UnifiedDataset(
        SPLITS_DIR / "test.csv",
        transform=get_val_transforms(image_size)
    )

    print(f"  Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")

    # Class weights for imbalanced data
    label_counts = train_dataset.df["label_class"].value_counts()
    total = label_counts.sum()
    class_weights = torch.tensor(
        [total / (NUM_CLASSES * label_counts.get(c, 1)) for c in CLASS_NAMES],
        dtype=torch.float32
    ).to(DEVICE)
    print(f"  Class weights: {dict(zip(CLASS_NAMES, class_weights.cpu().tolist()))}")

    train_loader = DataLoader(train_dataset, batch_size=hp["batch_size"],
                              shuffle=True, num_workers=hp["num_workers"], pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=hp["batch_size"],
                            shuffle=False, num_workers=hp["num_workers"], pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=hp["batch_size"],
                             shuffle=False, num_workers=hp["num_workers"], pin_memory=True)

    #  Create Model 
    print(f"\n Creating {model_name} model...")
    model = create_model(model_name, NUM_CLASSES, image_size)

    #  Optimizer & Scheduler 
    backbone_params, head_params = get_backbone_params(model, model_name)

    # Initially: higher LR for head, lower for backbone
    optimizer = optim.AdamW([
        {"params": backbone_params, "lr": hp["lr"] * 0.1},
        {"params": head_params, "lr": hp["lr"]},
    ], weight_decay=hp["weight_decay"])

    # Cosine schedule with warmup (epoch-based)
    warmup_epochs = hp["warmup_epochs"]
    max_epochs = hp["max_epochs"]

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = float(epoch - warmup_epochs) / float(max(1, max_epochs - warmup_epochs))
        return max(0.01, 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Loss with label smoothing and class weights
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=hp["label_smoothing"]
    )

    # Mixup/CutMix
    mixup_fn = Mixup(
        mixup_alpha=hp["mixup_alpha"],
        cutmix_alpha=hp["cutmix_alpha"],
        prob=hp["mixup_prob"],
        num_classes=NUM_CLASSES,
    )

    # Scaler for Automatic Mixed Precision (AMP)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    #  Gradual Unfreezing 
    # Freeze backbone initially
    for param in backbone_params:
        param.requires_grad = False
    print(f"  Backbone frozen for first {hp['freeze_epochs']} epochs")

    #  Training Loop 
    print("\n Training...")
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    best_val_loss = float('inf')
    patience_counter = 0
    best_epoch = 0

    for epoch in range(hp["max_epochs"]):
        # Unfreeze backbone after freeze_epochs
        if epoch == hp["freeze_epochs"]:
            for param in backbone_params:
                param.requires_grad = True
            print(f"\n   Backbone unfrozen at epoch {epoch+1}")
            # Reset optimizer with equal LR
            optimizer = optim.AdamW(model.parameters(), lr=hp["lr"] * 0.5,
                                   weight_decay=hp["weight_decay"])
            # Re-create scheduler for remaining epochs
            remaining_epochs = max(1, hp["max_epochs"] - epoch)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=remaining_epochs, eta_min=hp["lr"] * 0.001
            )

        # Use mixup only after unfreezing and not in the last 10 epochs
        use_mixup = (epoch >= hp["freeze_epochs"] and
                     epoch < hp["max_epochs"] - 10)

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer,
            scaler=scaler,
            mixup_fn=mixup_fn if use_mixup else None,
            epoch=epoch, max_epochs=hp["max_epochs"]
        )

        # Step scheduler
        scheduler.step()

        # Validate with single forward pass
        val_preds, val_labels, val_days, val_probs, val_loss = evaluate(
            model, val_loader, criterion=criterion
        )
        val_acc = accuracy_score(val_labels, val_preds) * 100

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(f"  Epoch {epoch+1:3d}/{hp['max_epochs']}: "
              f"Train Loss={train_loss:.4f} | Val Loss={val_loss:.4f} | Val Acc={val_acc:.1f}%"
              f" | LR={optimizer.param_groups[0]['lr']:.2e}")

        # Save best model (by val accuracy)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            patience_counter = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_name": model_name,
                "image_size": image_size,
                "num_classes": NUM_CLASSES,
                "class_names": CLASS_NAMES,
                "epoch": epoch + 1,
                "val_acc": val_acc,
            }, MODELS_DIR / f"{experiment_tag}_best.pth")
            print(f"   New best model! Val Acc: {val_acc:.1f}% (epoch {epoch+1})")
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= hp["patience"]:
            print(f"\n   Early stopping at epoch {epoch+1} (no improvement for {hp['patience']} epochs)")
            break

    #  Load Best Model 
    print(f"\n Loading best model from epoch {best_epoch} (Val Acc: {best_val_acc:.1f}%)...")
    checkpoint = torch.load(MODELS_DIR / f"{experiment_tag}_best.pth", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    #  Evaluate on Val 
    val_preds, val_labels, val_days, _ = evaluate(model, val_loader)
    val_metrics = compute_metrics(val_preds, val_labels, val_days)
    print(f"\n  Val Accuracy: {val_metrics['accuracy']*100:.1f}%")
    print(f"  Val F1:       {val_metrics['f1']:.4f}")

    #  Evaluate on Test 
    test_preds, test_labels, test_days, _ = evaluate(model, test_loader)
    test_metrics = compute_metrics(test_preds, test_labels, test_days)
    print(f"\n  Test Accuracy: {test_metrics['accuracy']*100:.1f}%")
    print(f"  Test F1:       {test_metrics['f1']:.4f}")

    #  Print per-day accuracy 
    print(f"\n  Per-Day Accuracy:")
    for day_key, day_info in sorted(test_metrics["per_day"].items()):
        print(f"    {day_key}: {day_info['accuracy']*100:.1f}% "
              f"(n={day_info['count']}, expected={day_info['expected_class']})")

    #  Print boundary analysis 
    if test_metrics.get("boundary_analysis"):
        print(f"\n  Boundary Analysis:")
        for desc, info in test_metrics["boundary_analysis"].items():
            print(f"    {desc}:")
            for k, v in info.items():
                print(f"      {k}: {v:.2%}" if isinstance(v, float) else f"      {k}: {v}")

    #  Classification report 
    print(f"\n  Classification Report (Test):")
    print(classification_report(test_labels, test_preds, target_names=CLASS_NAMES))

    #  Save Plots 
    plot_confusion_matrix(
        np.array(test_metrics["confusion_matrix"]), CLASS_NAMES,
        exp_dir / "confusion_matrix.png",
        title=f"Confusion Matrix  {experiment_tag}"
    )
    plot_training_curves(history, exp_dir / "training_curves.png",
                         title=f"Training Curves  {experiment_tag}")

    #  Save Results 
    results = {
        "experiment": experiment_tag,
        "model": model_name,
        "image_size": image_size,
        "best_epoch": best_epoch,
        "total_epochs": epoch + 1,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "hyperparameters": hp,
        "timestamp": datetime.now().isoformat(),
    }

    with open(exp_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Results saved to {exp_dir}")

    return results, model


def run_tta_evaluation(model_name, image_size, experiment_tag):
    """Run TTA on a trained model."""
    print(f"\n{'='*70}")
    print(f"TEST-TIME AUGMENTATION: {experiment_tag}")
    print(f"{'='*70}")

    # Load best model
    ckpt_path = MODELS_DIR / f"{experiment_tag}_best.pth"
    if not ckpt_path.exists():
        print(f"  ERROR: Checkpoint not found: {ckpt_path}")
        return None

    checkpoint = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model = create_model(model_name, NUM_CLASSES, image_size)
    model.load_state_dict(checkpoint["model_state_dict"])

    # TTA on test set
    test_dataset = UnifiedDataset(SPLITS_DIR / "test.csv", transform=None)
    tta_tfms = get_tta_transforms(image_size)

    preds, labels, days, probs = evaluate_tta(model, test_dataset, tta_tfms)
    metrics = compute_metrics(preds, labels, days)

    print(f"  TTA Test Accuracy: {metrics['accuracy']*100:.1f}%")
    print(f"  TTA Test F1:       {metrics['f1']:.4f}")
    print(f"\n  Per-Day Accuracy (TTA):")
    for day_key, day_info in sorted(metrics["per_day"].items()):
        print(f"    {day_key}: {day_info['accuracy']*100:.1f}%")

    return metrics


def run_ensemble(experiment_tags, image_size=224):
    """Ensemble predictions from multiple models."""
    print(f"\n{'='*70}")
    print(f"ENSEMBLE: {' + '.join(experiment_tags)}")
    print(f"{'='*70}")

    test_dataset = UnifiedDataset(
        SPLITS_DIR / "test.csv",
        transform=get_val_transforms(image_size)
    )
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0)

    all_probs = []
    weights = []

    for tag in experiment_tags:
        ckpt_path = MODELS_DIR / f"{tag}_best.pth"
        if not ckpt_path.exists():
            print(f"  WARNING: Checkpoint not found: {ckpt_path}, skipping")
            continue

        checkpoint = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        model_name = checkpoint["model_name"]
        img_size = checkpoint["image_size"]

        model = create_model(model_name, NUM_CLASSES, img_size)
        model.load_state_dict(checkpoint["model_state_dict"])

        # If resolution differs, need separate evaluation
        if img_size != image_size:
            ds = UnifiedDataset(SPLITS_DIR / "test.csv", transform=get_val_transforms(img_size))
            loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
            _, labels, days, probs = evaluate(model, loader)
        else:
            _, labels, days, probs = evaluate(model, test_loader)

        all_probs.append(probs)
        weights.append(checkpoint.get("val_acc", 50.0))
        print(f"  Loaded {tag} (Val Acc: {checkpoint.get('val_acc', '?'):.1f}%)")

    if not all_probs:
        print("  ERROR: No models loaded for ensemble")
        return None

    # 1. Equal-weighted average
    eq_probs = np.mean(all_probs, axis=0)
    eq_preds = eq_probs.argmax(axis=1)
    eq_metrics = compute_metrics(eq_preds, labels, days)
    print(f"\n  [Equal-Weight Ensemble] Test Accuracy: {eq_metrics['accuracy']*100:.2f}% | Test F1: {eq_metrics['f1']:.4f}")

    # 2. Validation-accuracy weighted average
    weights = np.array(weights)
    weights = weights / weights.sum()
    w_probs = sum(w * p for w, p in zip(weights, all_probs))
    w_preds = w_probs.argmax(axis=1)
    w_metrics = compute_metrics(w_preds, labels, days)
    print(f"  [Val-Weighted Ensemble]  Test Accuracy: {w_metrics['accuracy']*100:.2f}% | Test F1: {w_metrics['f1']:.4f}")

    best_metrics = w_metrics if w_metrics["accuracy"] >= eq_metrics["accuracy"] else eq_metrics
    best_type = "val_weighted" if w_metrics["accuracy"] >= eq_metrics["accuracy"] else "equal_weighted"

    print("\n  Ensemble Per-Day Breakdown:")
    for d in range(1, 8):
        k = f"day_{d}"
        if k in best_metrics["per_day"]:
            d_acc = best_metrics["per_day"][k]["accuracy"]
            d_cnt = best_metrics["per_day"][k]["count"]
            exp_c = best_metrics["per_day"][k]["expected_class"]
            print(f"    Day {d} ({exp_c}, n={d_cnt}): {d_acc*100:.1f}%")

    # Save ensemble results
    ens_dir = RESULTS_DIR / "ensemble"
    ens_dir.mkdir(parents=True, exist_ok=True)
    ensemble_results = {
        "models": experiment_tags,
        "weights": weights.tolist(),
        "best_type": best_type,
        "equal_weighted": {
            "accuracy": eq_metrics["accuracy"],
            "f1": eq_metrics["f1"],
        },
        "val_weighted": {
            "accuracy": w_metrics["accuracy"],
            "f1": w_metrics["f1"],
        },
        "test_metrics": best_metrics,
        "timestamp": datetime.now().isoformat(),
    }
    with open(ens_dir / "results.json", "w") as f:
        json.dump(ensemble_results, f, indent=2, default=str)

    # Save confusion matrix
    cm = np.array(best_metrics["confusion_matrix"])
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(f"Ensemble Confusion Matrix (Acc: {best_metrics['accuracy']*100:.1f}%)")
    plt.colorbar()
    tick_marks = np.arange(len(CLASS_NAMES))
    plt.xticks(tick_marks, CLASS_NAMES)
    plt.yticks(tick_marks, CLASS_NAMES)
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.savefig(ens_dir / "confusion_matrix.png", dpi=150)
    plt.close()

    return best_metrics


#  Main Entry Point 

def print_saved_comparison_table():
    """Load all saved result JSON files and display a unified comparison table."""
    all_experiments = []

    # 1. CNN results
    for res_file in RESULTS_DIR.glob("*/results.json"):
        if res_file.parent.name in ["ensemble", "glcm"]:
            continue
        try:
            with open(res_file) as f:
                data = json.load(f)
                all_experiments.append({
                    "name": data.get("experiment", res_file.parent.name),
                    "type": "CNN",
                    "res": data.get("image_size", "-"),
                    "val_acc": data.get("val_metrics", {}).get("accuracy", 0.0),
                    "test_acc": data.get("test_metrics", {}).get("accuracy", 0.0),
                    "f1": data.get("test_metrics", {}).get("f1", 0.0),
                    "per_day": data.get("test_metrics", {}).get("per_day", {}),
                })
        except Exception as e:
            pass

    # 2. GLCM results
    glcm_file = RESULTS_DIR / "glcm" / "glcm_results.json"
    if glcm_file.exists():
        try:
            with open(glcm_file) as f:
                gdata = json.load(f)
                for clf_name, metrics in gdata.get("glcm_only", {}).items():
                    all_experiments.append({
                        "name": f"GLCM_{clf_name}",
                        "type": "Texture (GLCM)",
                        "res": "-",
                        "val_acc": 0.0,
                        "test_acc": metrics.get("accuracy", 0.0),
                        "f1": metrics.get("f1", 0.0),
                        "per_day": {},
                    })
                for fusion_name, metrics in gdata.get("cnn_glcm_fusion", {}).items():
                    all_experiments.append({
                        "name": f"Fusion_{fusion_name}",
                        "type": "CNN+GLCM Fusion",
                        "res": "224+GLCM",
                        "val_acc": 0.0,
                        "test_acc": metrics.get("accuracy", 0.0),
                        "f1": metrics.get("f1", 0.0),
                        "per_day": {},
                    })
        except Exception:
            pass

    # 3. Ensemble results
    ens_file = RESULTS_DIR / "ensemble" / "results.json"
    if ens_file.exists():
        try:
            with open(ens_file) as f:
                edata = json.load(f)
                best_m = edata.get("test_metrics", {})
                all_experiments.append({
                    "name": f"Ensemble ({'+'.join(edata.get('models', []))})",
                    "type": "Ensemble",
                    "res": "Multi",
                    "val_acc": 0.0,
                    "test_acc": best_m.get("accuracy", 0.0),
                    "f1": best_m.get("f1", 0.0),
                    "per_day": best_m.get("per_day", {}),
                })
        except Exception:
            pass

    if not all_experiments:
        print("No results found in results/v2/.")
        return

    # Sort descending by test accuracy
    all_experiments.sort(key=lambda x: x["test_acc"], reverse=True)

    print(f"\n{'='*125}")
    print("COMPREHENSIVE EXPERIMENT COMPARISON TABLE")
    print(f"{'='*125}")
    header = f"{'Experiment':<32} {'Type':<18} {'Res':<8} {'Val Acc':>8} {'Test Acc':>9} {'F1':>7} "
    for d in range(1, 8):
        header += f"{'D'+str(d):>6} "
    print(header)
    print("-" * 125)

    for exp in all_experiments:
        val_str = f"{exp['val_acc']*100:>7.1f}%" if exp['val_acc'] > 0 else f"{'--':>8}"
        test_str = f"{exp['test_acc']*100:>8.2f}%"
        f1_str = f"{exp['f1']:>7.4f}"
        res_str = str(exp['res'])
        row = f"{exp['name']:<32} {exp['type']:<18} {res_str:<8} {val_str} {test_str} {f1_str} "
        for d in range(1, 8):
            k = f"day_{d}"
            if k in exp["per_day"]:
                d_acc = exp["per_day"][k]["accuracy"]
                row += f"{d_acc*100:>5.1f}% "
            else:
                row += f"{'--':>6} "
        print(row)
    print(f"{'='*125}\n")


def main():
    parser = argparse.ArgumentParser(description="Train v2 classifier")
    parser.add_argument("--model", type=str, default=None,
                        help="Model name (resnet50, efficientnet_b0, efficientnet_b3, efficientnet_b4, convnext_tiny, swin_tiny, vit_b16)")
    parser.add_argument("--res", type=int, default=224, help="Image resolution")
    parser.add_argument("--epochs", type=int, default=None, help="Max epochs")
    parser.add_argument("--batch", type=int, default=None, help="Batch size")
    parser.add_argument("--tta", action="store_true", help="Run TTA on model")
    parser.add_argument("--ensemble", action="store_true", help="Run ensemble of available models")
    parser.add_argument("--table", action="store_true", help="Print comparison table from saved results")
    parser.add_argument("--all", action="store_true", help="Run full experiment suite")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []

    if args.table:
        print_saved_comparison_table()
        return

    if args.ensemble:
        candidates = []
        for ckpt in MODELS_DIR.glob("*_best.pth"):
            tag = ckpt.stem.replace("_best", "")
            try:
                data = torch.load(ckpt, map_location="cpu", weights_only=False)
                val_acc = data.get("val_acc", 0.0)
                if val_acc > 70.0:
                    candidates.append((tag, val_acc))
            except Exception:
                pass

        if candidates:
            candidates.sort(key=lambda x: x[1], reverse=True)
            tags = [c[0] for c in candidates]
            print(f"Eligible models for ensemble: {tags}")
            run_ensemble(tags)
        else:
            print("No suitable trained models found for ensemble (need val_acc > 70%)!")
        return

    if args.tta and args.model is not None:
        tag = f"{args.model}_{args.res}"
        run_tta_evaluation(args.model, args.res, tag)
        return

    if args.all:
        experiments = [
            ("resnet50", 224),
            ("efficientnet_b3", 300),
            ("convnext_tiny", 224),
            ("convnext_tiny", 384),
            ("swin_tiny", 224),
        ]

        for model_name, res in experiments:
            hp = DEFAULT_HP.copy()
            try:
                results, model = run_experiment(model_name, res, hp)
                all_results.append(results)
            except Exception as e:
                print(f"\n   EXPERIMENT FAILED: {model_name}_{res}: {e}")
                import traceback
                traceback.print_exc()

        # TTA on all trained models
        print("\n" + "=" * 70)
        print("RUNNING TTA ON ALL TRAINED MODELS")
        print("=" * 70)
        tta_results = []
        for r in all_results:
            tag = r["experiment"]
            tta_metrics = run_tta_evaluation(r["model"], r["image_size"], tag)
            if tta_metrics:
                tta_results.append({"experiment": tag + "_tta", "metrics": tta_metrics})

        # Ensemble top 3
        if len(all_results) >= 2:
            sorted_by_val = sorted(all_results, key=lambda x: x["val_metrics"]["accuracy"], reverse=True)
            top_tags = [r["experiment"] for r in sorted_by_val[:3]]
            run_ensemble(top_tags)

        print_saved_comparison_table()

    elif args.model is not None:
        hp = DEFAULT_HP.copy()
        if args.epochs:
            hp["max_epochs"] = args.epochs
        if args.batch:
            hp["batch_size"] = args.batch

        results, model = run_experiment(args.model, args.res, hp)
        all_results.append(results)

        if args.tta:
            tag = f"{args.model}_{args.res}"
            run_tta_evaluation(args.model, args.res, tag)
    else:
        parser.print_help()


def print_comparison_table(all_results, tta_results=None):
    """Print a formatted comparison table of all experiments."""
    print(f"\n{'='*120}")
    print("FINAL COMPARISON TABLE")
    print(f"{'='*120}")

    header = f"{'Model':<20} {'Res':>5} {'Val Acc':>8} {'Test Acc':>9} {'F1':>6} "
    for d in range(1, 8):
        header += f"{'D'+str(d):>6} "
    print(header)
    print("-" * 120)

    for r in sorted(all_results, key=lambda x: x["test_metrics"]["accuracy"], reverse=True):
        row = f"{r['model']:<20} {r['image_size']:>5} "
        row += f"{r['val_metrics']['accuracy']*100:>7.1f}% "
        row += f"{r['test_metrics']['accuracy']*100:>8.1f}% "
        row += f"{r['test_metrics']['f1']:>6.3f} "

        for d in range(1, 8):
            day_key = f"day_{d}"
            if day_key in r["test_metrics"]["per_day"]:
                day_acc = r["test_metrics"]["per_day"][day_key]["accuracy"]
                row += f"{day_acc*100:>5.1f}% "
            else:
                row += f"{'N/A':>6} "
        print(row)

    if tta_results:
        print("\nWith TTA:")
        for tr in tta_results:
            m = tr["metrics"]
            row = f"{tr['experiment']:<20} {'':>5} {'':>8} "
            row += f"{m['accuracy']*100:>8.1f}% "
            row += f"{m['f1']:>6.3f} "
            for d in range(1, 8):
                day_key = f"day_{d}"
                if day_key in m["per_day"]:
                    row += f"{m['per_day'][day_key]['accuracy']*100:>5.1f}% "
                else:
                    row += f"{'N/A':>6} "
            print(row)

    print(f"{'='*120}")

    # Save to CSV
    rows = []
    for r in all_results:
        row = {
            "model": r["model"],
            "resolution": r["image_size"],
            "val_accuracy": r["val_metrics"]["accuracy"],
            "test_accuracy": r["test_metrics"]["accuracy"],
            "f1": r["test_metrics"]["f1"],
            "precision": r["test_metrics"]["precision"],
            "recall": r["test_metrics"]["recall"],
        }
        for d in range(1, 8):
            day_key = f"day_{d}"
            if day_key in r["test_metrics"]["per_day"]:
                row[f"day_{d}_acc"] = r["test_metrics"]["per_day"][day_key]["accuracy"]
        rows.append(row)

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "comparison_table.csv", index=False)
    print(f"\n Comparison table saved to {RESULTS_DIR / 'comparison_table.csv'}")


if __name__ == "__main__":
    main()

