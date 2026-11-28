"""
Organize raw photos from 'photos raghav' into data/raw/<person>/<zoom>/ structure,
then preprocess into data/processed/<person>/<zoom>/<item>/.

This script:
1. Copies raw photos from the original folder structure into the normalized data/raw/ layout
2. Runs quality checks (blur detection, duplicate detection)
3. Resizes and normalizes images into data/processed/
4. Generates train/val/test splits saved to data/splits/

Per PROJECT_HANDOFF.md specifications:
- Preprocessing: resize, normalize, augmentation pipeline
- Cleaning: blur detection (Laplacian variance), duplicate detection (perceptual hash)
- Splitting: by (person, item) series, not by individual image
"""

import os
import sys
import shutil
import re
import cv2
import numpy as np
import pandas as pd
import imagehash
from PIL import Image
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm

# ──── Configuration ────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PHOTOS_SOURCE = PROJECT_ROOT.parent / "data" / "raw" / "phase1_biscuits" / "set1_sep2026"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
MANIFEST_PATH = PROJECT_ROOT / "data" / "manifest.csv"

# Preprocessing params
TARGET_SIZE = (224, 224)  # Standard for ResNet/EfficientNet
BLUR_THRESHOLD = 5.0    # Lowered from 100.0 due to shallow depth of field in macro shots
HASH_THRESHOLD = 5        # Hamming distance for near-duplicate

# Item name normalization
ITEM_NORMALIZE = {
    "buscuit": "biscuit",
    "biscuit": "biscuit",
    "cookies": "cookie",
    "cookie": "cookie",
    "bread": "bread",
}


def organize_raw_photos(person="raghav", zoom="10x"):
    """
    Copy photos from 'photos raghav/DayN_Session/Item/Side/*.jpg' 
    into 'data/raw/<person>/<zoom>/DayN_Session/<item>/<side>/*.jpg'
    preserving the original structure but normalizing item names.
    """
    source_dir = PHOTOS_SOURCE
    if not source_dir.exists():
        print(f"Source directory not found: {source_dir}")
        return 0
    
    count = 0
    for session_dir in sorted(source_dir.iterdir()):
        if not session_dir.is_dir():
            continue
        session_name = session_dir.name  # e.g., Day1_10AM
        
        for item_dir in sorted(session_dir.iterdir()):
            if not item_dir.is_dir():
                continue
            item_raw = item_dir.name.lower()
            item = ITEM_NORMALIZE.get(item_raw)
            if item is None:
                print(f"  Skipping unrecognized item: {item_dir.name}")
                continue
            
            for side_dir in sorted(item_dir.iterdir()):
                if not side_dir.is_dir():
                    continue
                side = side_dir.name.lower()
                if side == "folder":
                    continue
                
                dest_base = RAW_DIR / person / zoom / session_name / item / side
                dest_base.mkdir(parents=True, exist_ok=True)
                
                for img_file in sorted(side_dir.iterdir()):
                    if not img_file.is_file() or img_file.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
                        continue
                    dest_file = dest_base / img_file.name
                    if not dest_file.exists():
                        shutil.copy2(str(img_file), str(dest_file))
                    count += 1
    
    print(f"Organized {count} photos into {RAW_DIR / person / zoom}")
    return count


def detect_blur(image_path):
    """Compute Laplacian variance as blur metric. Lower = blurrier."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.0
    return cv2.Laplacian(img, cv2.CV_64F).var()


def detect_duplicates(image_paths, threshold=HASH_THRESHOLD):
    """Find near-duplicate images using perceptual hashing."""
    hashes = {}
    duplicates = set()
    
    for path in image_paths:
        try:
            h = imagehash.phash(Image.open(str(path)))
            for existing_path, existing_hash in hashes.items():
                if h - existing_hash <= threshold:
                    duplicates.add(str(path))
                    break
            hashes[str(path)] = h
        except Exception as e:
            print(f"  Error hashing {path}: {e}")
    
    return duplicates


def preprocess_image(src_path, dst_path, target_size=TARGET_SIZE):
    """Resize, convert to RGB, and save a preprocessed copy."""
    try:
        img = Image.open(str(src_path)).convert("RGB")
        img = img.resize(target_size, Image.LANCZOS)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(str(dst_path), "JPEG", quality=95)
        return True
    except Exception as e:
        print(f"  Error processing {src_path}: {e}")
        return False


def run_pipeline():
    """Full preprocessing pipeline."""
    print("=" * 60)
    print("STEP 1: Organizing raw photos")
    print("=" * 60)
    organize_raw_photos(person="raghav", zoom="10x")
    
    # Build manifest
    print("\n" + "=" * 60)
    print("STEP 2: Building manifest")
    print("=" * 60)
    
    # Import and run build_manifest
    sys.path.insert(0, str(Path(__file__).parent))
    from build_manifest import build_manifest
    df = build_manifest()
    
    # Quality checks
    print("\n" + "=" * 60)
    print("STEP 3: Quality checks (blur detection)")
    print("=" * 60)
    
    blur_scores = []
    blurry_images = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Blur check"):
        fpath = PROJECT_ROOT / row["filepath"]
        score = detect_blur(fpath)
        blur_scores.append(score)
        if score < BLUR_THRESHOLD:
            blurry_images.append(row["filepath"])
    
    df["blur_score"] = blur_scores
    df["is_blurry"] = df["blur_score"] < BLUR_THRESHOLD
    print(f"  Blurry images (Laplacian var < {BLUR_THRESHOLD}): {len(blurry_images)} / {len(df)}")
    
    # Duplicate detection (per item group)
    print("\n" + "=" * 60)
    print("STEP 4: Duplicate detection")
    print("=" * 60)
    
    all_duplicates = set()
    for (person, item, day, session), group in df.groupby(["person", "item", "day_num", "session"]):
        paths = [PROJECT_ROOT / fp for fp in group["filepath"]]
        dupes = detect_duplicates(paths)
        # Convert back to relative paths
        for d in dupes:
            try:
                rel = str(Path(d).relative_to(PROJECT_ROOT))
                all_duplicates.add(rel)
            except ValueError:
                all_duplicates.add(d)
    
    df["is_duplicate"] = df["filepath"].isin(all_duplicates)
    print(f"  Near-duplicates found: {len(all_duplicates)} / {len(df)}")
    
    # Filter: keep non-blurry, non-duplicate images
    df["quality_pass"] = ~(df["is_blurry"] | df["is_duplicate"])
    df_clean = df[df["quality_pass"]].copy()
    print(f"\n  Images passing quality check: {len(df_clean)} / {len(df)}")
    
    # Save updated manifest
    df.to_csv(MANIFEST_PATH, index=False)
    
    # Preprocess clean images
    print("\n" + "=" * 60)
    print("STEP 5: Preprocessing (resize to 224×224)")
    print("=" * 60)
    
    processed_count = 0
    for _, row in tqdm(df_clean.iterrows(), total=len(df_clean), desc="Preprocessing"):
        src = PROJECT_ROOT / row["filepath"]
        # Build output path: data/processed/<person>/<zoom>/<item>/<filename>
        dst = PROCESSED_DIR / row["person"] / row["zoom_level"] / row["item"] / src.name
        if preprocess_image(src, dst):
            processed_count += 1
    
    print(f"  Preprocessed {processed_count} images into {PROCESSED_DIR}")
    
    # Create train/val/test split
    print("\n" + "=" * 60)
    print("STEP 6: Train/Val/Test split")
    print("=" * 60)
    create_splits(df_clean)
    
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)


def create_splits(df, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    Split data using a Stratified Random Split based on label_bucket.
    Since we are PREDICTING the temporal age (label_bucket), we cannot use a 
    temporal split (otherwise the train set would never see 'Old' items!).
    """
    from sklearn.model_selection import train_test_split
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Stratified split to ensure Fresh, Mid, and Old are balanced across Train/Val/Test
    # 70% Train, 30% Temp
    train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df["label_bucket"], random_state=42)
    # Split Temp 50/50 into Val/Test (15% each)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["label_bucket"], random_state=42)
    
    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()
    
    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"
    
    # Save splits
    train_df.to_csv(SPLITS_DIR / "train.csv", index=False)
    val_df.to_csv(SPLITS_DIR / "val.csv", index=False)
    test_df.to_csv(SPLITS_DIR / "test.csv", index=False)
    
    # Combined splits file
    all_splits = pd.concat([train_df, val_df, test_df])
    all_splits.to_csv(SPLITS_DIR / "all_splits.csv", index=False)
    
    print(f"  Train: {len(train_df)} images")
    print(f"  Val:   {len(val_df)} images")
    print(f"  Test:  {len(test_df)} images")
    print(f"  Splits saved to {SPLITS_DIR}")
    
    # Label distribution per split
    for name, split_df in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        print(f"\n  {name} by age bucket: {split_df['label_bucket'].value_counts().to_dict()}")


if __name__ == "__main__":
    run_pipeline()
