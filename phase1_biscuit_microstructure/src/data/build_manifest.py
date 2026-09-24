"""
Build manifest.csv from raw photo directory structure.

Scans data/raw/<person>/<zoom>/<DayN_Session>/<item>/<side>/*.jpg
and extracts metadata into a single CSV manifest.

Handles naming inconsistencies in the source folder:
  - "Buscuit" / "Biscuit" → normalized to "biscuit"
  - "Cookies" / "Cookie" → normalized to "cookie"
  - "Bread" → normalized to "bread" (prepared for future data)
"""

import os
import re
import sys
import pandas as pd
from PIL import Image
from PIL.ExifTags import TAGS
from datetime import datetime
from pathlib import Path

# ──── Configuration ────
# Adjust these paths as needed
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
MANIFEST_PATH = PROJECT_ROOT / "data" / "manifest.csv"

# Timeline label thresholds (in days)
FRESH_MAX_DAYS = 1    # Day 0–1 → Fresh
MID_MAX_DAYS = 4      # Day 2–4 → Mid
# Day 5+ → Old

# ──── Item name normalization ────
ITEM_NORMALIZE = {
    "buscuit": "biscuit",
    "biscuit": "biscuit",
    "cookies": "cookie",
    "cookie": "cookie",
    "bread": "bread",
}

def extract_exif_datetime(filepath):
    """Extract DateTimeOriginal from EXIF; return None if unavailable."""
    try:
        img = Image.open(filepath)
        exif_data = img._getexif()
        if exif_data:
            for tag_id, value in exif_data.items():
                tag = TAGS.get(tag_id, tag_id)
                if tag == "DateTimeOriginal":
                    return datetime.strptime(value, "%Y:%m:%d %H:%M:%S")
    except Exception:
        pass
    return None

def extract_datetime_from_filename(filename):
    """
    Parse timestamps from Android-style filenames like:
    IMG_20260911_114653520.jpg → 2026-09-11 11:46:53
    """
    match = re.search(r"(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})", filename)
    if match:
        y, mo, d, h, mi, s = match.groups()
        return datetime(int(y), int(mo), int(d), int(h), int(mi), int(s))
    return None

def parse_day_session(folder_name):
    """
    Parse folder names like 'Day1_10AM' → (1, 'morning')
    or 'Day7_10PM' → (7, 'night')
    """
    match = re.match(r"Day(\d+)_(10AM|10PM)", folder_name, re.IGNORECASE)
    if match:
        day_num = int(match.group(1))
        session = "morning" if "AM" in match.group(2).upper() else "night"
        return day_num, session
    return None, None

def assign_label_bucket(elapsed_days):
    """Assign timeline label based on elapsed days."""
    if elapsed_days <= FRESH_MAX_DAYS:
        return "fresh"
    elif elapsed_days <= MID_MAX_DAYS:
        return "mid"
    else:
        return "old"

def build_manifest():
    """Walk data/raw/ and build the manifest DataFrame."""
    records = []
    
    if not RAW_DATA_DIR.exists():
        print(f"ERROR: Raw data directory not found: {RAW_DATA_DIR}")
        sys.exit(1)
    
    # Walk: data/raw/<person>/<zoom>/<DayN_Session>/<item>/<side>/*.jpg
    for person_dir in sorted(RAW_DATA_DIR.iterdir()):
        if not person_dir.is_dir():
            continue
        person = person_dir.name.lower()
        
        for zoom_dir in sorted(person_dir.iterdir()):
            if not zoom_dir.is_dir():
                continue
            zoom_level = zoom_dir.name  # e.g., "10x"
            
            for session_dir in sorted(zoom_dir.iterdir()):
                if not session_dir.is_dir():
                    continue
                day_num, session = parse_day_session(session_dir.name)
                if day_num is None:
                    print(f"  WARNING: Skipping unrecognized session folder: {session_dir.name}")
                    continue
                
                for item_dir in sorted(session_dir.iterdir()):
                    if not item_dir.is_dir():
                        continue
                    item_raw = item_dir.name.lower()
                    item = ITEM_NORMALIZE.get(item_raw)
                    if item is None:
                        print(f"  WARNING: Unrecognized item folder '{item_dir.name}', skipping.")
                        continue
                    
                    for side_dir in sorted(item_dir.iterdir()):
                        if not side_dir.is_dir():
                            # Could be files directly in item folder
                            if side_dir.is_file() and side_dir.suffix.lower() in ('.jpg', '.jpeg', '.png'):
                                side = "unknown"
                                fpath = side_dir
                                capture_dt = extract_exif_datetime(str(fpath))
                                if capture_dt is None:
                                    capture_dt = extract_datetime_from_filename(fpath.name)
                                exif_present = capture_dt is not None
                                
                                records.append({
                                    "filepath": str(fpath.relative_to(PROJECT_ROOT)),
                                    "person": person,
                                    "zoom_level": zoom_level,
                                    "item": item,
                                    "side": side,
                                    "day_num": day_num,
                                    "session": session,
                                    "capture_datetime": capture_dt.isoformat() if capture_dt else None,
                                    "exif_present": exif_present,
                                })
                            continue
                        
                        side = side_dir.name.lower()
                        if side == "folder":
                            # Stray directory in Day5_10AM/Cookie — skip
                            continue
                        
                        for img_file in sorted(side_dir.iterdir()):
                            if not img_file.is_file():
                                continue
                            if img_file.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
                                continue
                            
                            capture_dt = extract_exif_datetime(str(img_file))
                            if capture_dt is None:
                                capture_dt = extract_datetime_from_filename(img_file.name)
                            exif_present = capture_dt is not None
                            
                            records.append({
                                "filepath": str(img_file.relative_to(PROJECT_ROOT)),
                                "person": person,
                                "zoom_level": zoom_level,
                                "item": item,
                                "side": side,
                                "day_num": day_num,
                                "session": session,
                                "capture_datetime": capture_dt.isoformat() if capture_dt else None,
                                "exif_present": exif_present,
                            })
    
    if not records:
        print("ERROR: No images found. Check that data/raw/ is organized correctly.")
        sys.exit(1)
    
    df = pd.DataFrame(records)
    
    # Compute elapsed days (day_num is 1-indexed; elapsed_days starts at 0)
    df["elapsed_days"] = df["day_num"] - 1
    # Add session offset: night = +0.5 day
    df["elapsed_days"] = df["elapsed_days"] + df["session"].map({"morning": 0.0, "night": 0.5})
    
    # Assign label buckets
    df["label_bucket"] = df["elapsed_days"].apply(assign_label_bucket)
    
    # Save
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(MANIFEST_PATH, index=False)
    
    # Summary
    print(f"\n{'='*60}")
    print(f"MANIFEST BUILT: {MANIFEST_PATH}")
    print(f"{'='*60}")
    print(f"Total images: {len(df)}")
    print(f"\nBy person:  {df['person'].value_counts().to_dict()}")
    print(f"By item:    {df['item'].value_counts().to_dict()}")
    print(f"By zoom:    {df['zoom_level'].value_counts().to_dict()}")
    print(f"By side:    {df['side'].value_counts().to_dict()}")
    print(f"By label:   {df['label_bucket'].value_counts().to_dict()}")
    print(f"EXIF found: {df['exif_present'].sum()} / {len(df)}")
    print(f"{'='*60}\n")
    
    return df


if __name__ == "__main__":
    build_manifest()
