"""Capture-condition-only features (no product content): global image statistics and EXIF.

Used as the leakage baseline: if these alone predict real/fake, the label leaks through how the
photo was taken. Two feature sets: capture_stats (measured statistics) and capture_exif (ISO,
exposure time, flash). Saved in the same npz layout as deep features (emb [N, 1, D]).
"""
import numpy as np
import pandas as pd

from .common import FEATS, SPLITS

STATS = ["brightness", "contrast_rms", "sharpness_lapvar", "sharpness_tenengrad", "noise_sigma", "cct_approx",
         "rb_ratio", "saturation", "border_brightness", "border_std", "centre_border_diff",
         "frac_clipped_high", "frac_clipped_low"]
EXIF = ["exif_ISOSpeedRatings", "exif_ExposureTime", "flash"]

if __name__ == "__main__":
    df = pd.read_csv(SPLITS)
    FEATS.mkdir(parents=True, exist_ok=True)
    for name, cols in [("capture_stats", STATS), ("capture_exif", EXIF), ("capture_all", STATS + EXIF)]:
        X = df[cols].astype(float).fillna(0).values
        X[:, [i for i, c in enumerate(cols) if c in ("sharpness_lapvar", "sharpness_tenengrad", "exif_ExposureTime")]] = \
            np.log1p(X[:, [i for i, c in enumerate(cols) if c in ("sharpness_lapvar", "sharpness_tenengrad", "exif_ExposureTime")]] * 1000)
        np.savez(FEATS / f"{name}.npz", emb=X[:, None, :].astype(np.float32), ids=df.id.values, scale_of_crop=np.array([0]))
        print(name, X.shape)
