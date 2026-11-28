"""
Train & Evaluate CoTF Exposure-Corrected Model
=============================================
Implements Prof. Sumit's exact protocol:
"Using the above we will perform exposure correction of the input image and then
train our model using exposure-corrected image. At inference time we will again
correct image-exposure and use that preprocessed image for inference."

1. Pre-caches CoTF-corrected images for train, val, test using official HUST-IAL/CoTF.
2. Fine-tunes ConvNeXt-Tiny (the best model) on the CoTF exposure-corrected dataset.
3. Evaluates on CoTF-corrected test set and compares with baseline.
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
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import timm
from timm.data.mixup import Mixup
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from illumination.exposure_corrector import ExposureCorrector

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES  = 3
CLASS_NAMES  = ["new", "mid", "old"]
CLASS_TO_IDX = {n: i for i, n in enumerate(CLASS_NAMES)}

PHASE1_ROOT = PROJECT_ROOT.parent / "phase1_biscuit_microstructure"
SPLITS_DIR = PHASE1_ROOT / "data" / "v2_splits"
MODELS_DIR = PROJECT_ROOT / "models" / "illumination_robust"
OUT_DIR    = PROJECT_ROOT / "results" / "illumination_robust"
COTF_CACHE = PROJECT_ROOT / "data" / "cached_cotf_512"
COTF_CACHE.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)


def cache_cotf_split(csv_path, desc="Processing"):
    df = pd.read_csv(csv_path)
    df = df[df["label_class"].isin(CLASS_NAMES)].reset_index(drop=True)
    ec = ExposureCorrector(use_fallback=False)
    
    cotf_paths = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc=desc):
        p = row["cached_filepath"] if "cached_filepath" in row and pd.notna(row["cached_filepath"]) else row["filepath"]
        out_path = COTF_CACHE / f"{Path(p).stem}_cotf.jpg"
        if not out_path.exists():
            with Image.open(p) as img:
                corrected = ec.correct(img.convert("RGB"))
                corrected.save(out_path, "JPEG", quality=92)
        cotf_paths.append(str(out_path))
    
    df["cotf_filepath"] = cotf_paths
    return df


class CoTFDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["cotf_filepath"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = CLASS_TO_IDX[row["label_class"]]
        return img, label


def get_transforms(image_size=224):
    norm = transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        norm,
    ])
    val_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        norm,
    ])
    return train_tf, val_tf


def train_cotf_model(train_df, val_df, epochs=15):
    print(f"\n{'='*70}")
    print(f"  TRAINING CONVNEXT-TINY ON COTF EXPOSURE-CORRECTED DATASET")
    print(f"{'='*70}")

    train_tf, val_tf = get_transforms(224)
    train_ds = CoTFDataset(train_df, transform=train_tf)
    val_ds   = CoTFDataset(val_df,   transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False, num_workers=0)

    # Load baseline pre-trained ConvNeXt-Tiny weights as starting point (transfer learning)
    model = timm.create_model("convnext_tiny", pretrained=False, num_classes=NUM_CLASSES)
    base_pth = PHASE1_ROOT / "models" / "v2" / "convnext_tiny_224_best.pth"
    ckpt = torch.load(base_pth, map_location=DEVICE, weights_only=False)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model = model.to(DEVICE)
    print("  ✓ Initialized with baseline ConvNeXt-Tiny checkpoint")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_val_acc = 0.0
    best_state = None

    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
            _, pred = out.max(1)
            correct += pred.eq(labels).sum().item()
            total += len(labels)

        scheduler.step()
        train_acc = correct / total

        # Validation
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                out = model(imgs)
                _, pred = out.max(1)
                val_correct += pred.eq(labels).sum().item()
                val_total += len(labels)

        val_acc = val_correct / val_total
        print(f"  Epoch {epoch+1:2d}/{epochs} | Train Loss: {total_loss/total:.4f} | Train Acc: {train_acc*100:.2f}% | Val Acc: {val_acc*100:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = model.state_dict()
            torch.save(best_state, MODELS_DIR / "convnext_tiny_cotf_trained.pth")

    print(f"\n  ✓ Best Validation Accuracy on CoTF: {best_val_acc*100:.2f}%")
    model.load_state_dict(best_state)
    return model


def main():
    print(f"Device: {DEVICE}")
    print("Pre-caching CoTF dataset...")
    train_df = cache_cotf_split(SPLITS_DIR / "train.csv", desc="CoTF Train")
    val_df   = cache_cotf_split(SPLITS_DIR / "val.csv",   desc="CoTF Val")
    test_df  = cache_cotf_split(SPLITS_DIR / "test.csv",  desc="CoTF Test")

    # Train model
    model = train_cotf_model(train_df, val_df, epochs=12)

    # Evaluate on Test Set
    print(f"\n{'='*70}")
    print("  EVALUATION: CoTF-TRAINED MODEL ON CoTF-TEST SET")
    print(f"{'='*70}")
    _, val_tf = get_transforms(224)

    subsets = [
        ("Full Test Set (309 images)", test_df),
        ("10x Dataset (74 images - old_raghav)", test_df[test_df["source"] == "old_raghav"]),
        ("New Set (235 images - new_raghav)", test_df[test_df["source"] == "new_raghav"]),
    ]

    results = {}
    model.eval()
    with torch.no_grad():
        for sub_name, df_sub in subsets:
            ds = CoTFDataset(df_sub, transform=val_tf)
            loader = DataLoader(ds, batch_size=32, shuffle=False)
            all_preds, all_labels = [], []
            for imgs, labels in loader:
                imgs = imgs.to(DEVICE)
                preds = model(imgs).argmax(1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.numpy())

            acc = accuracy_score(all_labels, all_preds) * 100
            report = classification_report(all_labels, all_preds, target_names=CLASS_NAMES, output_dict=True)
            results[sub_name] = {
                "accuracy": round(acc, 2),
                "per_class": {k: round(v["f1-score"]*100, 2) for k, v in report.items() if k in CLASS_NAMES}
            }
            print(f"  >> {sub_name:<38}: {acc:6.2f}% | F1: new={results[sub_name]['per_class']['new']:.1f}%, mid={results[sub_name]['per_class']['mid']:.1f}%, old={results[sub_name]['per_class']['old']:.1f}%")

    with open(OUT_DIR / "cotf_retrained_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  ✓ Results saved to: {OUT_DIR / 'cotf_retrained_results.json'}")


if __name__ == "__main__":
    main()
