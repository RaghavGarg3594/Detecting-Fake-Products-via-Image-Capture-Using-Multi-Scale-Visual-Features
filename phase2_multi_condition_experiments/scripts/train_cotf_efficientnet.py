"""
Train EfficientNet-B3 on CoTF Exposure-Corrected Dataset & Build CoTF Ensemble
=============================================================================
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
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES  = 3
CLASS_NAMES  = ["new", "mid", "old"]
CLASS_TO_IDX = {n: i for i, n in enumerate(CLASS_NAMES)}

PHASE1_ROOT = PROJECT_ROOT.parent / "phase1_biscuit_microstructure"
SPLITS_DIR = PHASE1_ROOT / "data" / "v2_splits"
MODELS_DIR = PROJECT_ROOT / "models" / "illumination_robust"
OUT_DIR    = PROJECT_ROOT / "results" / "illumination_robust"
COTF_CACHE = PROJECT_ROOT / "data" / "cached_cotf_512"


def load_cotf_df(csv_path):
    df = pd.read_csv(csv_path)
    df = df[df["label_class"].isin(CLASS_NAMES)].reset_index(drop=True)
    cotf_paths = []
    for idx, row in df.iterrows():
        p = row["cached_filepath"] if "cached_filepath" in row and pd.notna(row["cached_filepath"]) else row["filepath"]
        out_path = COTF_CACHE / f"{Path(p).stem}_cotf.jpg"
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


def get_transforms(image_size=300):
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


def train_efficientnet(train_df, val_df, epochs=12):
    print(f"\n{'='*70}")
    print(f"  TRAINING EFFICIENTNET-B3 (300px) ON COTF EXPOSURE-CORRECTED DATASET")
    print(f"{'='*70}")

    train_tf, val_tf = get_transforms(300)
    train_ds = CoTFDataset(train_df, transform=train_tf)
    val_ds   = CoTFDataset(val_df,   transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=16, shuffle=False, num_workers=0)

    model = timm.create_model("efficientnet_b3", pretrained=False, num_classes=NUM_CLASSES)
    base_pth = PHASE1_ROOT / "models" / "v2" / "efficientnet_b3_300_best.pth"
    ckpt = torch.load(base_pth, map_location=DEVICE, weights_only=False)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model = model.to(DEVICE)
    print("  ✓ Initialized with baseline EfficientNet-B3 checkpoint")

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
            torch.save(best_state, MODELS_DIR / "efficientnet_b3_cotf_trained.pth")

    print(f"\n  ✓ Best Validation Accuracy on CoTF: {best_val_acc*100:.2f}%")
    model.load_state_dict(best_state)
    return model


def main():
    print(f"Using device: {DEVICE}")
    train_df = load_cotf_df(SPLITS_DIR / "train.csv")
    val_df   = load_cotf_df(SPLITS_DIR / "val.csv")
    test_df  = load_cotf_df(SPLITS_DIR / "test.csv")

    eff_model = train_efficientnet(train_df, val_df, epochs=12)

    # Load ConvNeXt-Tiny CoTF model
    conv_model = timm.create_model("convnext_tiny", pretrained=False, num_classes=NUM_CLASSES)
    conv_state = torch.load(MODELS_DIR / "convnext_tiny_cotf_trained.pth", map_location=DEVICE, weights_only=False)
    conv_model.load_state_dict(conv_state)
    conv_model = conv_model.to(DEVICE)
    conv_model.eval()
    eff_model.eval()

    _, conv_val_tf = get_transforms(224)
    _, eff_val_tf  = get_transforms(300)

    subsets = [
        ("Full Test Set (309 images)", test_df),
        ("10x Dataset (74 images - old_raghav)", test_df[test_df["source"] == "old_raghav"]),
        ("New Set (235 images - new_raghav)", test_df[test_df["source"] == "new_raghav"]),
    ]

    all_results = {}

    print(f"\n{'='*70}")
    print("  EVALUATION: COTF-TRAINED MODELS & ENSEMBLE")
    print(f"{'='*70}")

    for sub_name, df_sub in subsets:
        conv_ds = CoTFDataset(df_sub, transform=conv_val_tf)
        eff_ds  = CoTFDataset(df_sub, transform=eff_val_tf)

        conv_loader = DataLoader(conv_ds, batch_size=32, shuffle=False)
        eff_loader  = DataLoader(eff_ds,  batch_size=32, shuffle=False)

        # Get logits
        conv_probs, eff_probs, labels = [], [], []
        with torch.no_grad():
            for imgs, lbls in conv_loader:
                p = torch.softmax(conv_model(imgs.to(DEVICE)), dim=1).cpu().numpy()
                conv_probs.extend(p)
                labels.extend(lbls.numpy())

            for imgs, _ in eff_loader:
                p = torch.softmax(eff_model(imgs.to(DEVICE)), dim=1).cpu().numpy()
                eff_probs.extend(p)

        conv_probs = np.array(conv_probs)
        eff_probs  = np.array(eff_probs)
        labels     = np.array(labels)

        # Accuracies
        conv_preds = np.argmax(conv_probs, axis=1)
        eff_preds  = np.argmax(eff_probs, axis=1)
        ens_probs  = 0.55 * conv_probs + 0.45 * eff_probs
        ens_preds  = np.argmax(ens_probs, axis=1)

        conv_acc = accuracy_score(labels, conv_preds) * 100
        eff_acc  = accuracy_score(labels, eff_preds) * 100
        ens_acc  = accuracy_score(labels, ens_preds) * 100

        print(f"\nSubset: {sub_name}")
        print(f"  ConvNeXt-Tiny (CoTF-trained) : {conv_acc:6.2f}%")
        print(f"  EfficientNet-B3 (CoTF-trained): {eff_acc:6.2f}%")
        print(f"  Ensemble (CoTF-trained)      : {ens_acc:6.2f}%")

        all_results[sub_name] = {
            "convnext_tiny": round(conv_acc, 2),
            "efficientnet_b3": round(eff_acc, 2),
            "ensemble": round(ens_acc, 2),
            "ens_report": classification_report(labels, ens_preds, target_names=CLASS_NAMES, output_dict=True)
        }

    with open(OUT_DIR / "cotf_ensemble_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n✓ Saved results to {OUT_DIR / 'cotf_ensemble_results.json'}")


if __name__ == "__main__":
    main()
