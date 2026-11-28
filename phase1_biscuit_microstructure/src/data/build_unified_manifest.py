"""
Unified Manifest Builder  Phase 1
====================================
Merges ALL photo sources into one dataset with 3-class labeling:
  - new  (Day 1 + Day 2)
  - mid  (Day 3 + Day 4)
  - old  (Day 5 + Day 6 + Day 7)

Sources:
  1. Old photos:  photos raghav/DayN_Session/Item/Side/*.jpg
  2. New photos:  new set of photos/Photos/{Day1+2, Day3+4, Day 5+6+7}/*.jpg

Steps:
  1. Scan both sources, build unified manifest with day_num metadata
  2. Detect and remove near-duplicate images (perceptual hash)
  3. Blur quality check
  4. Day-stratified train/val/test split
  5. Report class balance
"""

import os
import re
import sys
import hashlib
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm

import imagehash
import cv2

#  Configuration 
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OLD_PHOTOS_DIR = PROJECT_ROOT.parent / "data" / "raw" / "phase1_biscuits" / "set1_sep2026"
NEW_PHOTOS_DIR = PROJECT_ROOT.parent / "data" / "raw" / "phase1_biscuits" / "set2_oct2026"
MANIFEST_PATH = PROJECT_ROOT / "data" / "unified_manifest.csv"
SPLITS_DIR = PROJECT_ROOT / "data" / "v2_splits"

HASH_THRESHOLD = 5       # Hamming distance for near-duplicate
BLUR_THRESHOLD = 5.0     # Laplacian variance (low threshold for macro photos)

# Day-to-class mapping (FINAL labeling scheme)
DAY_TO_CLASS = {
    1: "new", 2: "new",
    3: "mid", 4: "mid",
    5: "old", 6: "old", 7: "old",
}

# Item name normalization (for old photos)
ITEM_NORMALIZE = {
    "buscuit": "biscuit", "biscuit": "biscuit",
    "cookies": "cookie",  "cookie": "cookie",
    "bread": "bread",
}


def parse_day_session(folder_name):
    """Parse 'Day1_10AM'  (1, 'morning') or 'Day7_10PM'  (7, 'night')."""
    match = re.match(r"Day(\d+)_(10AM|10PM)", folder_name, re.IGNORECASE)
    if match:
        day_num = int(match.group(1))
        session = "morning" if "AM" in match.group(2).upper() else "night"
        return day_num, session
    return None, None


def scan_old_photos():
    """Scan photos raghav/ with DayN_Session/Item/Side structure."""
    records = []
    if not OLD_PHOTOS_DIR.exists():
        print(f"  WARNING: Old photos directory not found: {OLD_PHOTOS_DIR}")
        return records

    for session_dir in sorted(OLD_PHOTOS_DIR.iterdir()):
        if not session_dir.is_dir():
            continue
        day_num, session = parse_day_session(session_dir.name)
        if day_num is None:
            print(f"  WARNING: Skipping unrecognized folder: {session_dir.name}")
            continue

        label_class = DAY_TO_CLASS.get(day_num)
        if label_class is None:
            continue

        for item_dir in sorted(session_dir.iterdir()):
            if not item_dir.is_dir():
                continue
            item_raw = item_dir.name.lower()
            item = ITEM_NORMALIZE.get(item_raw, item_raw)

            for side_dir in sorted(item_dir.iterdir()):
                if side_dir.is_file() and side_dir.suffix.lower() in ('.jpg', '.jpeg', '.png'):
                    # File directly in item dir
                    records.append({
                        "filepath": str(side_dir),
                        "source": "old_raghav",
                        "day_num": day_num,
                        "session": session,
                        "label_class": label_class,
                        "original_item": item,
                        "original_side": "unknown",
                    })
                    continue

                if not side_dir.is_dir():
                    continue
                side = side_dir.name.lower()
                if side == "folder":
                    continue

                for img_file in sorted(side_dir.iterdir()):
                    if not img_file.is_file():
                        continue
                    if img_file.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
                        continue
                    records.append({
                        "filepath": str(img_file),
                        "source": "old_raghav",
                        "day_num": day_num,
                        "session": session,
                        "label_class": label_class,
                        "original_item": item,
                        "original_side": side,
                    })

    return records


def scan_new_photos():
    """
    Scan new set of photos/Photos/{Day1+2, Day3+4, Day 5+6+7}.
    Parses YYYYMMDD dates from filenames to assign exact day numbers
    instead of a single representative day per folder.
    """
    records = []
    if not NEW_PHOTOS_DIR.exists():
        print(f"  WARNING: New photos directory not found: {NEW_PHOTOS_DIR}")
        return records

    # Mapping folder names to (class, list_of_day_numbers)
    folder_map = {
        "Day1+2":    ("new", [1, 2]),
        "Day3+4":    ("mid", [3, 4]),
        "Day 5+6+7": ("old", [5, 6, 7]),
    }

    for folder_name, (label_class, expected_days) in folder_map.items():
        folder_path = NEW_PHOTOS_DIR / folder_name
        if not folder_path.exists():
            print(f"  WARNING: Expected folder not found: {folder_path}")
            continue

        img_files = sorted([
            f for f in folder_path.iterdir()
            if f.is_file() and f.suffix.lower() in ('.jpg', '.jpeg', '.png')
        ])

        # Parse dates from filenames (format: IMG_YYYYMMDD_HHMMSSsss.jpg)
        file_dates = {}
        for img_file in img_files:
            date_match = re.match(r"IMG_(\d{8})_", img_file.name)
            if date_match:
                file_dates[img_file] = date_match.group(1)

        # Map unique dates to day numbers
        unique_dates = sorted(set(file_dates.values()))
        if len(unique_dates) == len(expected_days):
            date_to_day = {d: day for d, day in zip(unique_dates, expected_days)}
            print(f"  {folder_name}: {len(unique_dates)} unique dates mapped to days {expected_days}")
        elif len(unique_dates) > 0:
            # Distribute dates proportionally across expected days
            print(f"  INFO: {folder_name} has {len(unique_dates)} unique dates "
                  f"but expected {len(expected_days)} days. Using proportional assignment.")
            date_to_day = {}
            for i, d in enumerate(unique_dates):
                idx = min(i * len(expected_days) // max(len(unique_dates), 1),
                          len(expected_days) - 1)
                date_to_day[d] = expected_days[idx]
        else:
            # Fallback: use first expected day
            date_to_day = {}
            print(f"  WARNING: No dates parsed from {folder_name} filenames")

        for img_file in img_files:
            date_str = file_dates.get(img_file)
            if date_str and date_str in date_to_day:
                day_num = date_to_day[date_str]
            else:
                day_num = expected_days[0]  # fallback

            records.append({
                "filepath": str(img_file),
                "source": "new_raghav",
                "day_num": day_num,
                "session": "unknown",
                "label_class": label_class,
                "original_item": "unknown",
                "original_side": "unknown",
            })

    return records


def detect_blur(image_path):
    """Compute Laplacian variance as blur metric."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.0
    return cv2.Laplacian(img, cv2.CV_64F).var()


def detect_duplicates_global(df, threshold=HASH_THRESHOLD):
    """
    Find near-duplicate images using perceptual hashing.
    Groups duplicates and keeps the first occurrence.
    """
    print("\n  Computing perceptual hashes...")
    hashes = {}
    duplicates = set()

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="  Hashing"):
        try:
            h = imagehash.phash(Image.open(row["filepath"]).convert("RGB"))
            is_dup = False
            for existing_idx, existing_hash in hashes.items():
                if h - existing_hash <= threshold:
                    duplicates.add(idx)
                    is_dup = True
                    break
            if not is_dup:
                hashes[idx] = h
        except Exception as e:
            print(f"    Error hashing {row['filepath']}: {e}")
            duplicates.add(idx)  # Remove problematic images

    return duplicates


def create_day_stratified_split(df, val_ratio=0.15, test_ratio=0.10, seed=42):
    """
    From EACH day (17), hold out val_ratio for validation and test_ratio for test.
    This ensures every day is represented in train, val, and test.
    """
    np.random.seed(seed)
    train_indices = []
    val_indices = []
    test_indices = []

    for day in sorted(df["day_num"].unique()):
        day_df = df[df["day_num"] == day]
        n = len(day_df)
        indices = day_df.index.values.copy()
        np.random.shuffle(indices)

        n_test = max(1, int(n * test_ratio))
        n_val = max(1, int(n * val_ratio))
        n_train = n - n_test - n_val

        test_indices.extend(indices[:n_test])
        val_indices.extend(indices[n_test:n_test + n_val])
        train_indices.extend(indices[n_test + n_val:])

    df_train = df.loc[train_indices].copy()
    df_val = df.loc[val_indices].copy()
    df_test = df.loc[test_indices].copy()

    df_train["split"] = "train"
    df_val["split"] = "val"
    df_test["split"] = "test"

    return df_train, df_val, df_test


def main():
    print("=" * 70)
    print("PHASE 1: UNIFIED DATA PIPELINE")
    print("=" * 70)

    #  Step 1: Scan all photos 
    print("\n[1] Step 1: Scanning photo sources...")
    old_records = scan_old_photos()
    new_records = scan_new_photos()
    all_records = old_records + new_records

    print(f"  Old photos: {len(old_records)}")
    print(f"  New photos: {len(new_records)}")
    print(f"  Total:      {len(all_records)}")

    if not all_records:
        print("ERROR: No images found!")
        sys.exit(1)

    df = pd.DataFrame(all_records)

    #  Step 2: Class balance (before dedup) 
    print("\n[2] Step 2: Class balance (before cleaning)...")
    print(df["label_class"].value_counts().to_string())
    print(f"\nBy source: {df['source'].value_counts().to_dict()}")
    print(f"By day_num: {df['day_num'].value_counts().sort_index().to_dict()}")

    #  Step 3: Blur detection 
    print("\n[3] Step 3: Blur detection...")
    blur_scores = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="  Blur check"):
        score = detect_blur(row["filepath"])
        blur_scores.append(score)
    df["blur_score"] = blur_scores
    df["is_blurry"] = df["blur_score"] < BLUR_THRESHOLD
    n_blurry = df["is_blurry"].sum()
    print(f"  Blurry images: {n_blurry} / {len(df)}")

    #  Step 4: Duplicate detection 
    print("\n[4] Step 4: Duplicate detection (perceptual hash)...")
    dup_indices = detect_duplicates_global(df, HASH_THRESHOLD)
    df["is_duplicate"] = df.index.isin(dup_indices)
    print(f"  Near-duplicates found: {len(dup_indices)} / {len(df)}")

    #  Step 5: Filter 
    df["quality_pass"] = ~(df["is_blurry"] | df["is_duplicate"])
    df_clean = df[df["quality_pass"]].reset_index(drop=True)
    print(f"\n[OK] Images after quality filter: {len(df_clean)} / {len(df)}")

    #  Step 6: Class balance (after cleaning) 
    print("\n[5] Class balance (after cleaning):")
    balance = df_clean["label_class"].value_counts()
    print(balance.to_string())
    print(f"\nBy day_num:")
    for day in sorted(df_clean["day_num"].unique()):
        day_df = df_clean[df_clean["day_num"] == day]
        print(f"  Day {day}: {len(day_df)} images (class: {day_df['label_class'].iloc[0]})")

    #  Step 7: Day-stratified split 
    print("\n[6] Step 7: Day-stratified train/val/test split...")
    df_train, df_val, df_test = create_day_stratified_split(df_clean)

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    df_train.to_csv(SPLITS_DIR / "train.csv", index=False)
    df_val.to_csv(SPLITS_DIR / "val.csv", index=False)
    df_test.to_csv(SPLITS_DIR / "test.csv", index=False)

    # Combined file
    all_splits = pd.concat([df_train, df_val, df_test])
    all_splits.to_csv(SPLITS_DIR / "all_splits.csv", index=False)

    # Save full manifest
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(MANIFEST_PATH, index=False)

    #  Report 
    print(f"\n{'='*70}")
    print(f"SPLIT SUMMARY")
    print(f"{'='*70}")
    for name, split_df in [("Train", df_train), ("Val", df_val), ("Test", df_test)]:
        print(f"\n  {name}: {len(split_df)} images")
        print(f"    By class:  {split_df['label_class'].value_counts().to_dict()}")
        print(f"    By day:    {split_df['day_num'].value_counts().sort_index().to_dict()}")

    print(f"\n  Manifest saved to: {MANIFEST_PATH}")
    print(f"  Splits saved to:   {SPLITS_DIR}")
    print(f"{'='*70}\n")

    return df_clean


if __name__ == "__main__":
    main()

