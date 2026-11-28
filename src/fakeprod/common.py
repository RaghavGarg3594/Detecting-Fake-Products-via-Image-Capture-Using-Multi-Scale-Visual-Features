"""Shared paths, constants and image utilities for the Real-vs-Fake project."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw" / "phase3_phase4_socks"   # Adidas and Jockey photographs of both phones
CACHE = DATA / "cache2048"
SPLITS = DATA / "splits.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
MODELS = ROOT / "models"
FEATS = DATA / "features"

PERSONS = ["raghav", "shashwat"]
BRANDS = ["adidas", "jockey"]
ZOOMS = {"adidas": ["2x", "5x"], "jockey": ["3x", "6x", "10x"]}
ZOOM_NUM = {"2x": 2, "3x": 3, "5x": 5, "6x": 6, "10x": 10}
N_BLOCKS = 10            # contiguous temporal blocks per (person, brand, label, zoom) cell
TEST_BLOCKS = (2, 7)     # held-out test blocks (never used for training/tuning/selection)
SEEDS = (0, 1, 2)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_cached(path, max_side: int | None = None) -> Image.Image:
    """Load a cached (already EXIF-transposed, landscape) image, optionally downscaled fast."""
    img = Image.open(path)
    if max_side:
        img.draft("RGB", (max_side, max_side))
    img = img.convert("RGB")
    if max_side and max(img.size) > max_side:
        s = max_side / max(img.size)
        img = img.resize((round(img.size[0] * s), round(img.size[1] * s)), Image.BICUBIC)
    return img


def photometric_normalize(img: Image.Image, target_mean=128.0, target_std=48.0) -> Image.Image:
    """Remove global capture cues: gray-world white balance + luminance mean/std standardisation.

    Local texture (relative intensity structure) is preserved; global brightness, contrast and
    colour cast - which leak the label through flash/exposure/session differences - are removed.
    """
    a = np.asarray(img).astype(np.float32)
    ch_mean = a.reshape(-1, 3).mean(0) + 1e-6
    a = a * (ch_mean.mean() / ch_mean)                     # gray-world white balance
    lum = a @ np.array([0.299, 0.587, 0.114], np.float32)
    m, s = lum.mean(), lum.std() + 1e-6
    a = (a - m) / s * target_std + target_mean             # same affine map on every channel
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def to_gray3(img: Image.Image) -> Image.Image:
    return img.convert("L").convert("RGB")


def apply_variant(img: Image.Image, variant: str) -> Image.Image:
    if variant == "raw":
        return img
    if variant == "norm":
        return photometric_normalize(img)
    if variant == "gray":
        return to_gray3(photometric_normalize(img))
    raise ValueError(variant)


def crop_boxes(w: int, h: int, frac: float, max_crops: int):
    """Deterministic grid of square crops whose side = frac * short side."""
    c = max(16, int(round(frac * min(w, h))))
    if max_crops == 1:
        x, y = (w - c) // 2, (h - c) // 2
        return [(x, y, x + c, y + c)]
    nx = max(1, int(np.ceil(w / c)))
    ny = max(1, int(np.ceil(h / c)))
    xs = np.linspace(0, w - c, nx).round().astype(int) if nx > 1 else [max(0, (w - c) // 2)]
    ys = np.linspace(0, h - c, ny).round().astype(int) if ny > 1 else [max(0, (h - c) // 2)]
    boxes = [(int(x), int(y), int(x) + c, int(y) + c) for y in ys for x in xs]
    if len(boxes) > max_crops:
        idx = np.linspace(0, len(boxes) - 1, max_crops).round().astype(int)
        boxes = [boxes[i] for i in idx]
    return boxes


# Multi-scale views: (name, fraction of short side, max crops). 'global' = centre square.
SCALES = [("global", 1.0, 1), ("mid", 0.5, 6), ("fine", 0.25, 8), ("micro", 0.125, 8)]


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)
