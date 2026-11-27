"""Clean the inventory, build the image cache, and create leakage-controlled splits.

Steps
1. Drop exact (MD5) duplicates, keeping the copy without a "(n)" suffix.
2. Cache: EXIF-transpose, rotate portrait frames to landscape (removes the orientation leak),
   resize to 2048 px long side, JPEG q95 -> data/cache2048/<id>.jpg
3. Grouping: every (person, brand, label, zoom) cell was shot in ONE continuous session, so no
   product ID exists. Each cell is sorted by capture time and cut into N_BLOCKS contiguous
   temporal blocks; a block is the grouping unit (bursts/near-duplicates stay together).
   In burst cells (median inter-frame gap < 0.2 s) the first/last 10% of every block is purged
   so neighbouring blocks are separated by a time gap.
4. Held-out test = blocks TEST_BLOCKS of every cell (~20%). Never used for training, tuning,
   early stopping or model selection. Everything else is the development (dev) set.
Output: data/splits.csv
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from .common import CACHE, DATA, N_BLOCKS, RAW, SPLITS, TEST_BLOCKS

CACHE_SIDE = 2048


def cache_one(args):
    src, dst = args
    if os.path.exists(dst):
        return dst, None
    img = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    rotated = img.height > img.width
    if rotated:
        img = img.rotate(90, expand=True)
    s = CACHE_SIDE / max(img.size)
    img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    img.save(dst, quality=95)
    return dst, rotated


def main():
    df = pd.read_csv(DATA / "manifest_fakeprod.csv")
    n0 = len(df)
    df = df.sort_values(["dup_suffix", "path"]).drop_duplicates("md5", keep="first")
    print(f"dropped {n0 - len(df)} exact duplicates -> {len(df)} images")
    ms = df.exif_SubsecTimeOriginal.astype(int).astype(str).str.ljust(3, "0").str[:3].astype(int)
    df["t"] = pd.to_datetime(df.exif_DateTimeOriginal, format="%Y:%m:%d %H:%M:%S") + pd.to_timedelta(ms, unit="ms")
    df["id"] = df.md5.str[:12]
    df["flash"] = (df.exif_Flash.fillna(0).astype(int) % 2 == 1).astype(int)
    df["portrait_raw"] = ((df.width < df.height) & (df.exif_Orientation == 1)) | ((df.width > df.height) & (df.exif_Orientation == 6))
    CACHE.mkdir(parents=True, exist_ok=True)
    jobs = [(str(RAW / p), str(CACHE / f"{i}.jpg")) for p, i in zip(df.path, df.id)]
    with ProcessPoolExecutor(max_workers=14) as ex:
        list(ex.map(cache_one, jobs, chunksize=8))
    df["cache"] = [f"data/cache2048/{i}.jpg" for i in df.id]

    parts = []
    for key, d in df.sort_values("t").groupby(["person", "brand", "label", "zoom"]):
        d = d.copy()
        n = len(d)
        pos = np.arange(n)
        d["block"] = pos * N_BLOCKS // n
        d["pos_in_cell"] = pos
        burst = d.t.diff().dt.total_seconds().median() < 0.2
        bsize = d.groupby("block").block.transform("size").values
        rank = d.groupby("block").cumcount().values
        k = np.floor(0.10 * bsize).astype(int) if burst else np.zeros(n, int)
        d["purged"] = (rank < k) | (rank >= bsize - k)
        d["burst_cell"] = burst
        parts.append(d)
    df = pd.concat(parts)
    df["cell"] = df.person + "|" + df.brand + "|" + df.label + "|" + df.zoom
    df["group"] = df.cell + "|b" + df.block.astype(str)
    df["split"] = np.where(df.block.isin(TEST_BLOCKS), "test", "dev")
    df["y"] = (df.label == "fake").astype(int)
    keep = ["id", "cache", "path", "person", "brand", "label", "y", "zoom", "t", "block", "group", "cell",
            "split", "purged", "burst_cell", "flash", "width", "height", "brightness", "contrast_rms",
            "sharpness_lapvar", "sharpness_tenengrad", "noise_sigma", "cct_approx", "rb_ratio", "saturation",
            "border_brightness", "border_std", "centre_border_diff", "frac_clipped_high", "frac_clipped_low",
            "exif_ISOSpeedRatings", "exif_ExposureTime", "exif_FocalLengthIn35mmFilm", "exif_DigitalZoomRatio",
            "exif_Model", "phash"]
    df[keep].to_csv(SPLITS, index=False)
    u = df[~df.purged]
    print(u.groupby(["person", "brand", "zoom", "label", "split"]).size().unstack(["label", "split"]))
    print("purged:", int(df.purged.sum()))


if __name__ == "__main__":
    main()
