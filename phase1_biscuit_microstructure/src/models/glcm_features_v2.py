"""
GLCM Texture Feature Extraction & Fusion  Phase 3
===================================================
Extracts GLCM texture features at multiple distances and angles,
then fuses them with CNN embeddings for classification.

Three approaches:
1. GLCM-only  SVM / Random Forest / XGBoost
2. CNN embeddings  classifier (baseline)
3. CNN embeddings + GLCM  concatenate  MLP / XGBoost (fusion)
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import cv2
import joblib
from pathlib import Path
from tqdm import tqdm
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import timm
from PIL import Image

from skimage.feature import graycomatrix, graycoprops
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, f1_score

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    print("WARNING: xgboost not installed, skipping XGBoost experiments")

#  Configuration 
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SPLITS_DIR = PROJECT_ROOT / "data" / "v2_splits"
RESULTS_DIR = PROJECT_ROOT / "results" / "v2"
MODELS_DIR = PROJECT_ROOT / "models" / "v2"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_CLASSES = 3
CLASS_NAMES = ["new", "mid", "old"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}

# GLCM parameters
GLCM_DISTANCES = [1, 3, 5, 7]
GLCM_ANGLES = [0, np.pi/4, np.pi/2, 3*np.pi/4]
GLCM_PROPERTIES = ['contrast', 'correlation', 'energy', 'homogeneity', 'dissimilarity', 'ASM']
# Total GLCM features: 6 props  4 distances  4 angles = 96


def extract_glcm_features(image_path, target_size=224):
    """
    Extract GLCM features at multiple distances and angles.
    Returns: numpy array of shape (96,) = 6 properties  4 distances  4 angles
    """
    img = cv2.imread(str(image_path))
    if img is None:
        return None

    # Resize for consistency
    img = cv2.resize(img, (target_size, target_size))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Quantize to 64 levels to reduce computation
    gray_quantized = (gray / 4).astype(np.uint8)

    try:
        glcm = graycomatrix(
            gray_quantized,
            distances=GLCM_DISTANCES,
            angles=GLCM_ANGLES,
            levels=64,
            symmetric=True,
            normed=True
        )

        features = []
        for prop in GLCM_PROPERTIES:
            feat = graycoprops(glcm, prop).flatten()
            features.append(feat)

        return np.concatenate(features)
    except Exception as e:
        print(f"  Error extracting GLCM from {image_path}: {e}")
        return None


def extract_cnn_embeddings(model, dataloader, device=DEVICE):
    """
    Extract penultimate layer embeddings from a CNN model.
    Uses timm's forward_features + global average pooling.
    """
    model.eval()
    all_embeddings = []
    all_labels = []
    all_days = []

    with torch.no_grad():
        for images, labels, day_nums, paths in tqdm(dataloader, desc="  Extracting CNN embeddings"):
            images = images.to(device)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                features = model.forward_features(images)
                if hasattr(model, "forward_head"):
                    try:
                        features = model.forward_head(features, pre_logits=True)
                    except Exception:
                        if len(features.shape) == 4:
                            features = features.mean(dim=[2, 3])
                        elif len(features.shape) == 3:
                            features = features.mean(dim=1)
                else:
                    if len(features.shape) == 4:
                        features = features.mean(dim=[2, 3])
                    elif len(features.shape) == 3:
                        features = features.mean(dim=1)

            all_embeddings.append(features.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_days.extend(day_nums.numpy())

    embeddings = np.concatenate(all_embeddings, axis=0)
    return embeddings, np.array(all_labels), np.array(all_days)


class SimpleDataset(Dataset):
    """Simple dataset for loading images from CSV."""
    def __init__(self, csv_path, transform=None):
        self.df = pd.read_csv(csv_path)
        self.df = self.df[self.df["label_class"].isin(CLASS_NAMES)].reset_index(drop=True)
        self.transform = transform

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


def load_glcm_features(split, cache_dir=None):
    """Extract or load cached GLCM features for a split."""
    csv_path = SPLITS_DIR / f"{split}.csv"
    if cache_dir is None:
        cache_dir = RESULTS_DIR / "glcm_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"glcm_{split}.npz"

    if cache_path.exists():
        print(f"  Loading cached GLCM features from {cache_path}")
        data = np.load(cache_path)
        return data["features"], data["labels"], data["days"]

    df = pd.read_csv(csv_path)
    df = df[df["label_class"].isin(CLASS_NAMES)].reset_index(drop=True)

    features = []
    labels = []
    days = []
    failed = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"  GLCM [{split}]"):
        img_path = row["cached_filepath"] if "cached_filepath" in row and pd.notna(row["cached_filepath"]) else row["filepath"]
        feat = extract_glcm_features(img_path)
        if feat is not None:
            features.append(feat)
            labels.append(CLASS_TO_IDX[row["label_class"]])
            days.append(int(row["day_num"]))
        else:
            failed += 1

    if failed > 0:
        print(f"  WARNING: {failed} images failed GLCM extraction")

    features = np.array(features)
    labels = np.array(labels)
    days = np.array(days)

    # Cache
    np.savez(cache_path, features=features, labels=labels, days=days)
    print(f"  Cached {len(features)} GLCM feature vectors ({features.shape[1]} dims) to {cache_path}")

    return features, labels, days


def per_day_accuracy(preds, labels, days):
    """Compute accuracy per day."""
    results = {}
    for day in sorted(np.unique(days)):
        mask = days == day
        if mask.sum() > 0:
            results[f"day_{day}"] = float(accuracy_score(labels[mask], preds[mask]))
    return results


def run_glcm_only():
    """
    Approach 1: GLCM features  SVM / RF / XGBoost
    """
    print(f"\n{'='*70}")
    print("APPROACH 1: GLCM-ONLY CLASSIFIERS")
    print(f"{'='*70}")

    X_train, y_train, d_train = load_glcm_features("train")
    X_val, y_val, d_val = load_glcm_features("val")
    X_test, y_test, d_test = load_glcm_features("test")

    print(f"\n  Feature shape: {X_train.shape}")

    # Standardize
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    results = {}

    # Random Forest
    print("\n   Random Forest...")
    rf = RandomForestClassifier(n_estimators=300, max_depth=20, random_state=42, n_jobs=-1)
    rf.fit(X_train_s, y_train)
    rf_preds = rf.predict(X_test_s)
    rf_acc = accuracy_score(y_test, rf_preds)
    rf_f1 = f1_score(y_test, rf_preds, average='weighted')
    print(f"    Test Accuracy: {rf_acc*100:.1f}%  F1: {rf_f1:.3f}")
    print(f"    Per-day: {per_day_accuracy(rf_preds, y_test, d_test)}")
    results["random_forest"] = {"accuracy": rf_acc, "f1": rf_f1}

    # SVM
    print("\n   SVM (RBF)...")
    svm = SVC(kernel='rbf', probability=True, random_state=42, C=10, gamma='scale')
    svm.fit(X_train_s, y_train)
    svm_preds = svm.predict(X_test_s)
    svm_acc = accuracy_score(y_test, svm_preds)
    svm_f1 = f1_score(y_test, svm_preds, average='weighted')
    print(f"    Test Accuracy: {svm_acc*100:.1f}%  F1: {svm_f1:.3f}")
    print(f"    Per-day: {per_day_accuracy(svm_preds, y_test, d_test)}")
    results["svm"] = {"accuracy": svm_acc, "f1": svm_f1}

    # XGBoost
    if HAS_XGBOOST:
        print("\n   XGBoost...")
        xgb = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            random_state=42, eval_metric='mlogloss', use_label_encoder=False
        )
        xgb.fit(X_train_s, y_train, eval_set=[(X_val_s, y_val)], verbose=False)
        xgb_preds = xgb.predict(X_test_s)
        xgb_acc = accuracy_score(y_test, xgb_preds)
        xgb_f1 = f1_score(y_test, xgb_preds, average='weighted')
        print(f"    Test Accuracy: {xgb_acc*100:.1f}%  F1: {xgb_f1:.3f}")
        print(f"    Per-day: {per_day_accuracy(xgb_preds, y_test, d_test)}")
        results["xgboost"] = {"accuracy": xgb_acc, "f1": xgb_f1}

    # Save best
    best_name = max(results, key=lambda k: results[k]["accuracy"])
    best_model = {"random_forest": rf, "svm": svm}.get(best_name, xgb if HAS_XGBOOST else rf)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_model, "scaler": scaler}, MODELS_DIR / "glcm_only_best.pkl")
    print(f"\n   Best GLCM-only model: {best_name} ({results[best_name]['accuracy']*100:.1f}%)")

    return results


def run_cnn_glcm_fusion(cnn_model_name="efficientnet_b3", image_size=300):
    """
    Approach 3: CNN embeddings + GLCM  concatenate  XGBoost
    """
    print(f"\n{'='*70}")
    print(f"APPROACH 3: CNN ({cnn_model_name}) + GLCM FUSION")
    print(f"{'='*70}")

    # Load best CNN model
    best_tag = f"{cnn_model_name}_{image_size}"
    ckpt_path = MODELS_DIR / f"{best_tag}_best.pth"
    if not ckpt_path.exists():
        # Try to find any checkpoint for this model
        ckpts = list(MODELS_DIR.glob(f"{cnn_model_name}_*_best.pth"))
        if ckpts:
            ckpt_path = ckpts[0]
            best_tag = ckpt_path.stem.replace("_best", "")
            checkpoint = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
            image_size = checkpoint["image_size"]
        else:
            print(f"  ERROR: No checkpoint found for {cnn_model_name}")
            return None
    else:
        checkpoint = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)

    # Model name to timm name mapping
    TIMM_NAMES = {
        "resnet50": "resnet50",
        "efficientnet_b0": "efficientnet_b0",
        "efficientnet_b3": "efficientnet_b3",
        "efficientnet_b4": "efficientnet_b4",
        "convnext_tiny": "convnext_tiny",
        "swin_tiny": "swin_tiny_patch4_window7_224",
        "swin_base_384": "swin_base_patch4_window12_384",
        "vit_b16": "vit_base_patch16_224",
    }
    timm_model_name = TIMM_NAMES.get(cnn_model_name, cnn_model_name)

    model = timm.create_model(
        timm_model_name,
        pretrained=False, num_classes=NUM_CLASSES
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Extract CNN embeddings
    results = {}
    for split in ["train", "val", "test"]:
        ds = SimpleDataset(SPLITS_DIR / f"{split}.csv", transform=transform)
        loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
        embs, labels, days = extract_cnn_embeddings(model, loader)
        results[f"cnn_{split}"] = (embs, labels, days)
        print(f"  CNN embeddings [{split}]: shape={embs.shape}")

    # Load GLCM features
    for split in ["train", "val", "test"]:
        glcm_feats, glcm_labels, glcm_days = load_glcm_features(split)
        results[f"glcm_{split}"] = (glcm_feats, glcm_labels, glcm_days)

    # Fuse: concatenate CNN + GLCM
    X_train_fused = np.hstack([results["cnn_train"][0], results["glcm_train"][0]])
    X_val_fused = np.hstack([results["cnn_val"][0], results["glcm_val"][0]])
    X_test_fused = np.hstack([results["cnn_test"][0], results["glcm_test"][0]])
    y_train = results["cnn_train"][1]
    y_val = results["cnn_val"][1]
    y_test = results["cnn_test"][1]
    d_test = results["cnn_test"][2]

    print(f"\n  Fused feature shape: {X_train_fused.shape}")

    # Standardize
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train_fused)
    X_val_s = scaler.transform(X_val_fused)
    X_test_s = scaler.transform(X_test_fused)

    fusion_results = {}

    # XGBoost on fused
    if HAS_XGBOOST:
        print("\n   XGBoost on CNN+GLCM fused features...")
        xgb = XGBClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.05,
            random_state=42, eval_metric='mlogloss', use_label_encoder=False
        )
        xgb.fit(X_train_s, y_train, eval_set=[(X_val_s, y_val)], verbose=False)
        xgb_preds = xgb.predict(X_test_s)
        xgb_acc = accuracy_score(y_test, xgb_preds)
        xgb_f1 = f1_score(y_test, xgb_preds, average='weighted')
        print(f"    Fusion XGBoost Test Accuracy: {xgb_acc*100:.1f}%  F1: {xgb_f1:.3f}")
        print(f"    Per-day: {per_day_accuracy(xgb_preds, y_test, d_test)}")
        print(f"\n    Classification Report:")
        print(classification_report(y_test, xgb_preds, target_names=CLASS_NAMES))
        fusion_results["xgboost_fusion"] = {"accuracy": xgb_acc, "f1": xgb_f1}

        # Save
        joblib.dump({"model": xgb, "scaler": scaler, "cnn_model": cnn_model_name},
                    MODELS_DIR / "cnn_glcm_fusion_best.pkl")

    # Random Forest on fused
    print("\n   Random Forest on CNN+GLCM fused features...")
    rf = RandomForestClassifier(n_estimators=500, max_depth=20, random_state=42, n_jobs=-1)
    rf.fit(X_train_s, y_train)
    rf_preds = rf.predict(X_test_s)
    rf_acc = accuracy_score(y_test, rf_preds)
    rf_f1 = f1_score(y_test, rf_preds, average='weighted')
    print(f"    Fusion RF Test Accuracy: {rf_acc*100:.1f}%  F1: {rf_f1:.3f}")
    fusion_results["rf_fusion"] = {"accuracy": rf_acc, "f1": rf_f1}

    return fusion_results


def main():
    print("=" * 70)
    print("PHASE 3: GLCM TEXTURE FEATURES & FUSION")
    print("=" * 70)

    # Step 1: GLCM-only classifiers
    glcm_results = run_glcm_only()

    # Step 2: CNN+GLCM fusion
    # Try to fuse with the best available CNN model
    fusion_results = None
    for model_name, img_size in [
        ("efficientnet_b4", 384),
        ("efficientnet_b3", 300),
        ("convnext_tiny", 384),
        ("convnext_tiny", 224),
        ("resnet50", 384),
        ("resnet50", 224),
        ("vit_b16", 384),
        ("vit_b16", 224),
        ("swin_base_384", 384),
        ("swin_tiny", 224),
    ]:
        ckpt = MODELS_DIR / f"{model_name}_{img_size}_best.pth"
        if ckpt.exists():
            fusion_results = run_cnn_glcm_fusion(model_name, img_size)
            break

    # Save summary
    summary = {
        "glcm_only": glcm_results,
        "cnn_glcm_fusion": fusion_results,
        "timestamp": datetime.now().isoformat(),
    }
    (RESULTS_DIR / "glcm").mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "glcm" / "glcm_results.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\n GLCM results saved to {RESULTS_DIR / 'glcm' / 'glcm_results.json'}")


if __name__ == "__main__":
    main()

