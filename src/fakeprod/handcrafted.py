"""Handcrafted texture descriptors (Entrupy-style low-level features).

Computed on the photometrically normalised grayscale image (so global brightness/contrast cues are
removed) at two scales: the global centre square resized to 512 px, and a native-resolution 512 px
centre crop of the 2048-px cache (fine scale). Per scale:
  LBP uniform histograms (P,R) in {(8,1),(16,2),(24,3)}           -> 10+18+26 = 54
  GLCM (d in 1,3,5,7; 4 angles; 32 grey levels) 6 props, angle-avg -> 24
  Gabor (4 frequencies x 6 orientations) mean |response| + std       -> 48
  FFT radially averaged log power spectrum (24 bins)                 -> 24
  Wavelet db2 3-level detail energies (H,V,D) + approx stats         -> 11
Output: data/features/handcrafted__norm.npz  (emb [N, 2, 161] -> same layout as deep features)
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
import pywt
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from .common import FEATS, ROOT, SPLITS, load_cached, photometric_normalize

_GABOR = None


def gabor_bank():
    global _GABOR
    if _GABOR is None:
        _GABOR = [cv2.getGaborKernel((31, 31), sigma=0.56 / f, theta=t, lambd=1.0 / f, gamma=0.5, psi=0)
                  for f in (0.05, 0.1, 0.2, 0.35) for t in np.arange(6) * np.pi / 6]
    return _GABOR


def describe(g: np.ndarray) -> np.ndarray:
    g = g.astype(np.uint8)
    f = []
    for P, R in ((8, 1), (16, 2), (24, 3)):
        lbp = local_binary_pattern(g, P, R, "uniform")
        h, _ = np.histogram(lbp, bins=P + 2, range=(0, P + 2), density=True)
        f.append(h)
    q = (g // 8).astype(np.uint8)
    glcm = graycomatrix(q, [1, 3, 5, 7], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=32, symmetric=True, normed=True)
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"):
        f.append(graycoprops(glcm, prop).mean(1))
    gf = g.astype(np.float32) / 255.0
    gb = []
    for k in gabor_bank():
        r = np.abs(cv2.filter2D(gf, cv2.CV_32F, k))
        gb += [r.mean(), r.std()]
    f.append(np.array(gb))
    F = np.fft.fftshift(np.abs(np.fft.fft2(gf - gf.mean())) ** 2)
    h, w = F.shape
    yy, xx = np.indices(F.shape)
    r = np.hypot(yy - h / 2, xx - w / 2)
    bins = np.linspace(1, min(h, w) / 2, 25)
    f.append(np.array([np.log1p(F[(r >= bins[i]) & (r < bins[i + 1])].mean()) for i in range(24)]))
    coeffs = pywt.wavedec2(gf, "db2", level=3)
    wv = [coeffs[0].mean(), coeffs[0].std()]
    for lvl in coeffs[1:]:
        wv += [np.mean(c ** 2) for c in lvl]
    f.append(np.array(wv))
    return np.concatenate(f).astype(np.float32)


def one(path):
    img = photometric_normalize(load_cached(str(ROOT / path)))
    g = np.asarray(img.convert("L"))
    h, w = g.shape
    s = min(h, w)
    glob = cv2.resize(g[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2], (512, 512), interpolation=cv2.INTER_AREA)
    fine = g[h // 2 - 256:h // 2 + 256, w // 2 - 256:w // 2 + 256]
    return np.stack([describe(glob), describe(fine)])


def main():
    df = pd.read_csv(SPLITS)
    with ProcessPoolExecutor(max_workers=max(2, os.cpu_count() - 6)) as ex:
        emb = np.stack(list(ex.map(one, df.cache, chunksize=8)))
    FEATS.mkdir(parents=True, exist_ok=True)
    np.savez(FEATS / "handcrafted__norm.npz", emb=emb.astype(np.float32), ids=df.id.values, scale_of_crop=np.array([0, 2]))
    print("saved", emb.shape)


if __name__ == "__main__":
    main()
