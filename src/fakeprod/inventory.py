"""Build a per-image inventory of the Real-vs-Fake datasets.

For every JPEG under data/raw/ this records:
  person, brand, label, zoom (parsed from folder names), file size,
  full resolution, EXIF (device, focal length, exposure, ISO, flash, zoom ratio, time),
  capture timestamp (EXIF, falling back to filename), MD5, perceptual hashes, and
  measured image statistics computed on a fixed 1024-px long-side copy so they are
  comparable across devices: brightness, contrast, sharpness (variance of Laplacian,
  Tenengrad), noise estimate, colour cast (R/B ratio, approx. CCT), saturation,
  border/background uniformity, and centre-vs-border contrast.

Usage:  python -m src.fakeprod.inventory  -> data/manifest_fakeprod.csv
"""
from __future__ import annotations

import hashlib
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import ExifTags, Image

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "phase3_phase4_socks"
OUT = ROOT / "data" / "manifest_fakeprod.csv"
STAT_LONG_SIDE = 1024

TAGS = {v: k for k, v in ExifTags.TAGS.items()}
EXIF_FIELDS = ["Make", "Model", "LensModel", "FocalLength", "FocalLengthIn35mmFilm",
               "ExposureTime", "FNumber", "ISOSpeedRatings", "Flash", "DigitalZoomRatio",
               "WhiteBalance", "ExposureProgram", "ExposureBiasValue", "MeteringMode",
               "DateTimeOriginal", "SubsecTimeOriginal", "Software", "SceneCaptureType"]


def parse_folder(rel: Path):
    """Return (person, brand, label, zoom) from a path relative to data/raw."""
    parts = [p.lower() for p in rel.parts[:-1]]
    joined = "/".join(parts)
    person = "raghav" if "raghav" in parts[0] else "shashwat" if "shashwat" in parts[0] else None
    leaf = parts[-1]
    brand = "adidas" if "adidas" in joined else "jockey" if "jockey" in joined else None
    m = re.search(r"(\d+)\s*x$", leaf)
    zoom = f"{m.group(1)}x" if m else None
    if person == "raghav":
        cls_dir = parts[-2]  # 'adidas' / 'fake adidas' / 'jockey' / 'fake jockey'
    else:
        cls_dir = leaf
    label = "fake" if "fake" in cls_dir else "real"
    return person, brand, label, zoom


def filename_time(name: str):
    m = re.search(r"(20\d{6})_(\d{6})(?:_?(\d{3}))?", name)
    if not m:
        return None, None
    ts = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
    frac = m.group(3)
    return ts, frac


def exif_dict(img: Image.Image):
    out = {}
    try:
        ex = img.getexif()
        merged = dict(ex)
        try:
            merged.update(ex.get_ifd(0x8769))  # Exif IFD
        except Exception:
            pass
        for f in EXIF_FIELDS:
            v = merged.get(TAGS.get(f))
            if v is None:
                continue
            if isinstance(v, bytes):
                v = v.decode(errors="ignore").strip("\x00 ")
            elif hasattr(v, "numerator"):
                v = float(v)
            elif isinstance(v, tuple):
                v = str(v)
            out[f"exif_{f}"] = v
        out["exif_Orientation"] = merged.get(274)
    except Exception as e:  # pragma: no cover
        out["exif_error"] = str(e)
    return out


def approx_cct(r, g, b):
    """McCamy approximation of correlated colour temperature from mean sRGB."""
    rgb = np.array([r, g, b]) / 255.0
    rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    X, Y, Z = M @ rgb
    s = X + Y + Z
    if s <= 0:
        return np.nan
    x, y = X / s, Y / s
    n = (x - 0.3320) / (0.1858 - y)
    return 449 * n ** 3 + 3525 * n ** 2 + 6823.3 * n + 5520.33


def image_stats(rgb: np.ndarray):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    # Immerkaer fast noise estimate
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    noise = np.sqrt(np.pi / 2) / (6 * (w - 2) * (h - 2)) * np.abs(cv2.filter2D(gray, -1, k)[1:-1, 1:-1]).sum()
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    r, g, b = [rgb[..., i].mean() for i in range(3)]
    bw = max(4, int(0.08 * min(h, w)))
    border = np.concatenate([gray[:bw].ravel(), gray[-bw:].ravel(), gray[:, :bw].ravel(), gray[:, -bw:].ravel()])
    centre = gray[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    return {
        "brightness": gray.mean(),
        "contrast_rms": gray.std(),
        "sharpness_lapvar": lap.var(),
        "sharpness_tenengrad": float(np.mean(gx ** 2 + gy ** 2)),
        "noise_sigma": float(noise),
        "mean_r": r, "mean_g": g, "mean_b": b,
        "rb_ratio": r / max(b, 1e-3),
        "cct_approx": approx_cct(r, g, b),
        "saturation": hsv[..., 1].mean(),
        "frac_clipped_high": float((gray >= 250).mean()),
        "frac_clipped_low": float((gray <= 5).mean()),
        "border_brightness": border.mean(),
        "border_std": border.std(),
        "centre_brightness": centre.mean(),
        "centre_border_diff": centre.mean() - border.mean(),
    }


def process(path_str: str):
    path = Path(path_str)
    rel = path.relative_to(RAW)
    person, brand, label, zoom = parse_folder(rel)
    rec = {"path": str(rel).replace("\\", "/"), "filename": path.name, "person": person,
           "brand": brand, "label": label, "zoom": zoom, "file_bytes": path.stat().st_size}
    data = path.read_bytes()
    rec["md5"] = hashlib.md5(data).hexdigest()
    try:
        img = Image.open(path)
        rec["width"], rec["height"] = img.size
        rec["format"] = img.format
        rec["mode"] = img.mode
        rec.update(exif_dict(img))
        img.draft("RGB", (img.size[0] // 4, img.size[1] // 4))  # fast JPEG DCT downscale
        img = img.convert("RGB")
        from PIL import ImageOps
        img = ImageOps.exif_transpose(img)
        s = STAT_LONG_SIDE / max(img.size)
        img = img.resize((round(img.size[0] * s), round(img.size[1] * s)), Image.BILINEAR)
        rec["phash"] = str(imagehash.phash(img))
        rec["dhash"] = str(imagehash.dhash(img))
        rec.update(image_stats(np.asarray(img)))
        rec["ok"] = True
    except Exception as e:
        rec["ok"] = False
        rec["error"] = repr(e)
    ts, frac = filename_time(path.name)
    rec["fname_time"] = ts.isoformat() if ts else None
    rec["fname_burst_idx"] = frac
    rec["dup_suffix"] = bool(re.search(r"\(\d+\)\.jpe?g$", path.name, re.I))
    return rec


def main():
    files = sorted(str(p) for p in RAW.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".heic"})
    print(f"{len(files)} image files", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 4) - 4)) as ex:
        for i, r in enumerate(ex.map(process, files, chunksize=16)):
            rows.append(r)
            if i % 500 == 0:
                print(i, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print("wrote", OUT, df.shape)


if __name__ == "__main__":
    sys.exit(main())
