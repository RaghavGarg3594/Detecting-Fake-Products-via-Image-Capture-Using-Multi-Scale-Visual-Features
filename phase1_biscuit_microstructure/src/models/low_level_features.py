"""
Low-Level Microstructural Feature Extraction & Classification
===========================================================
Extracts classical texture descriptors (HOG and GLCM) from macro crops
and trains a Random Forest and SVM, serving as the low-level region
model described in the Phase 2 implementation plan.

Inspired by:
- Entrupy Patents: HOG/LBP + SVM
- Argun et al. (Bread staling): GLCM + Random Forest
"""

import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from skimage.feature import hog, graycomatrix, graycoprops
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
import joblib

# ──── Configuration ────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

CLASS_NAMES = [
    "biscuit_fresh", "biscuit_mid", "biscuit_old",
    "cookie_fresh", "cookie_mid", "cookie_old"
]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}

def extract_features(img_path):
    """
    Extract HOG and GLCM texture features from an image.
    """
    img = cv2.imread(str(img_path))
    if img is None:
        return None
        
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 1. HOG (Histogram of Oriented Gradients)
    # Extracts edge and gradient structure
    hog_features = hog(img_gray, orientations=9, pixels_per_cell=(16, 16),
                       cells_per_block=(2, 2), visualize=False, transform_sqrt=True)
    
    # 2. GLCM (Gray-Level Co-occurrence Matrix)
    # Extracts spatial relationship of pixels (contrast, correlation, energy, homogeneity)
    glcm = graycomatrix(img_gray, distances=[1, 5], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4], 
                        levels=256, symmetric=True, normed=True)
    
    contrast = graycoprops(glcm, 'contrast').flatten()
    correlation = graycoprops(glcm, 'correlation').flatten()
    energy = graycoprops(glcm, 'energy').flatten()
    homogeneity = graycoprops(glcm, 'homogeneity').flatten()
    
    glcm_features = np.hstack([contrast, correlation, energy, homogeneity])
    
    # Combine features
    combined = np.hstack([hog_features, glcm_features])
    return combined

def load_data(split="train"):
    """Load and extract features for a given split."""
    print(f"Extracting features for {split} split...")
    csv_path = SPLITS_DIR / f"{split}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {csv_path}")
        
    df = pd.read_csv(csv_path)
    # Create combined label
    df["combined_label"] = df["item"] + "_" + df["label_bucket"]
    df = df[df["combined_label"].isin(CLASS_NAMES)]
    
    X = []
    y = []
    
    from tqdm import tqdm
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Extracting {split}"):
        img_path = PROCESSED_DIR / row["person"] / row["zoom_level"] / row["item"] / Path(row["filepath"]).name
        if not img_path.exists():
            img_path = PROJECT_ROOT / row["filepath"]
            
        features = extract_features(img_path)
        if features is not None:
            X.append(features)
            combined_label = f"{row['item']}_{row['label_bucket']}"
            y.append(CLASS_TO_IDX[combined_label])
            
    return np.array(X), np.array(y)

def train_and_evaluate():
    print("=" * 60)
    print("LOW-LEVEL TEXTURE MODEL (HOG + GLCM)")
    print("=" * 60)
    
    X_train, y_train = load_data("train")
    X_val, y_val = load_data("val")
    X_test, y_test = load_data("test")
    
    print(f"\nTraining on {len(X_train)} samples...")
    print(f"Feature vector length: {X_train.shape[1]}")
    
    # Model 1: Random Forest (Reference: Argun et al.)
    print("\n🌲 Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    rf_preds = rf.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_preds)
    print(f"Random Forest Test Accuracy: {rf_acc:.4f}")
    
    # Model 2: SVM (Reference: Entrupy)
    print("\n📈 Training SVM...")
    svm = SVC(kernel='rbf', probability=True, random_state=42)
    svm.fit(X_train, y_train)
    
    svm_preds = svm.predict(X_test)
    svm_acc = accuracy_score(y_test, svm_preds)
    print(f"SVM Test Accuracy: {svm_acc:.4f}")
    
    # Save the best model
    best_model = rf if rf_acc > svm_acc else svm
    best_name = "RandomForest" if rf_acc > svm_acc else "SVM"
    
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODELS_DIR / "low_level_texture_model.pkl")
    print(f"\n✅ Saved best low-level model ({best_name}) to models/low_level_texture_model.pkl")
    
    print("\nClassification Report (Best Model):")
    print(classification_report(y_test, best_model.predict(X_test), target_names=CLASS_NAMES))

if __name__ == "__main__":
    train_and_evaluate()
